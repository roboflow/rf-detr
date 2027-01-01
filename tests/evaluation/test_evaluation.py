# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from collections.abc import Callable
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torchvision.ops import box_iou

from rfdetr.evaluation.matching import (
    _compute_mask_iou,
    _match_rows_with_crowd,
    _match_rows_without_crowd,
    _match_single_class_segm,
    _match_sorted_iou_matrix,
    build_matching_data,
    distributed_merge_matching_data,
    init_matching_accumulator,
    merge_matching_data,
)
from tests._markers import _requires_cuda, _requires_pycocotools

# ---------------------------------------------------------------------------
# _compute_mask_iou
# ---------------------------------------------------------------------------


def _bool_mask(h: int, w: int, rows: slice, cols: slice) -> torch.Tensor:
    """Return a [1, h, w] boolean mask with the specified region set to True.

    Examples:
        >>> _bool_mask(2, 2, slice(0, 1), slice(0, 2)).int().tolist()
        [[[1, 1], [0, 0]]]
    """
    m = torch.zeros(h, w, dtype=torch.bool)
    m[rows, cols] = True
    return m.unsqueeze(0)


class TestComputeMaskIou:
    """Unit tests for the private _compute_mask_iou helper."""

    @pytest.mark.parametrize(
        ("pred", "gt", "expected_iou"),
        [
            pytest.param(
                _bool_mask(4, 4, slice(0, 2), slice(0, 2)),
                _bool_mask(4, 4, slice(0, 2), slice(0, 2)),
                1.0,
                id="identical",
            ),
            pytest.param(
                _bool_mask(4, 4, slice(0, 2), slice(0, 2)),
                _bool_mask(4, 4, slice(2, 4), slice(2, 4)),
                0.0,
                id="disjoint",
            ),
            # 50% row overlap: rows 0-1 vs rows 1-2 -> inter=4, union=12
            pytest.param(
                _bool_mask(4, 4, slice(0, 2), slice(0, 4)),
                _bool_mask(4, 4, slice(1, 3), slice(0, 4)),
                4.0 / 12.0,
                id="partial-overlap",
            ),
            # all-zero masks: union is 0, must give 0.0 instead of dividing by zero
            pytest.param(
                _bool_mask(4, 4, slice(0, 0), slice(0, 0)), _bool_mask(4, 4, slice(0, 0), slice(0, 0)), 0.0, id="empty"
            ),
        ],
    )
    def test_known_iou_values(self, pred: torch.Tensor, gt: torch.Tensor, expected_iou: float) -> None:
        """Single-pair IoU is 1.0 for identical masks, 0.0 for disjoint or empty masks, and inter/union otherwise."""
        result = _compute_mask_iou(pred, gt)

        assert result.shape == (1, 1)
        assert float(result[0, 0]) == pytest.approx(expected_iou)

    @pytest.mark.parametrize(
        ("dtype", "height", "width", "covered_rows", "expected_iou"),
        [
            pytest.param(torch.bfloat16, 2, 257, 1, 0.5, id="rounding-at-match-threshold"),
            pytest.param(torch.float16, 256, 256, 256, 1.0, id="overflow-on-perfect-match"),
        ],
    )
    def test_mask_iou_under_autocast(
        self, dtype: torch.dtype, height: int, width: int, covered_rows: int, expected_iou: float
    ) -> None:
        """Autocast must neither round a 257-pixel intersection down to 256 nor overflow a 65,536-pixel one."""
        prediction = _bool_mask(height, width, slice(covered_rows), slice(None))
        target = torch.ones_like(prediction)

        with torch.autocast("cpu", dtype=dtype):
            result = _compute_mask_iou(prediction, target)

        assert result.item() == expected_iou

    def test_output_shape_n_by_m(self) -> None:
        """Output shape must be [N, M] for N predictions and M ground truths."""
        pred = torch.zeros(3, 4, 4, dtype=torch.bool)
        gt = torch.zeros(5, 4, 4, dtype=torch.bool)
        result = _compute_mask_iou(pred, gt)
        assert result.shape == (3, 5)

    @pytest.mark.parametrize("n", [0, 1, 3, 4, 5, 8, 9])
    @pytest.mark.parametrize("m", [0, 1, 3, 4, 5, 8, 9])
    @patch("rfdetr.evaluation.matching._MASK_IOU_CHUNK", 4)
    def test_chunked_output_matches_reference(self, n: int, m: int) -> None:
        """Chunking predictions AND ground truths must not change a single IoU value, including at chunk boundaries.

        Forces chunk size 4 on both axes so the sampled ``n``/``m`` values independently cross zero chunks (0), a
        partial first chunk (1, 3), exactly one chunk (4), a chunk plus one row (5), exactly two chunks (8), and two
        chunks plus one row (9). The reference recomputes the pre-chunking formula directly against plain tensors,
        independent of ``_compute_mask_iou``, so a regression that breaks chunking cannot also corrupt the oracle it is
        checked against.
        """
        generator = torch.Generator().manual_seed(0)
        h, w = 6, 6
        pred = torch.rand((n, h, w), generator=generator) > 0.5
        gt = torch.rand((m, h, w), generator=generator) > 0.5

        result = _compute_mask_iou(pred, gt)

        # `.view(n, -1)` is ambiguous when n=0 (0 elements into shape [0, -1]); anchor the flattened
        # width on h * w instead, which stays well defined at n=0/m=0 and is exactly what n or m masks
        # of an h x w mask flatten to either way.
        pred_flat = pred.view(-1, h * w).float()
        gt_flat = gt.view(-1, h * w).float()
        inter = torch.mm(pred_flat, gt_flat.t())
        pred_area = pred_flat.sum(dim=1, keepdim=True)
        gt_area = gt_flat.sum(dim=1, keepdim=True)
        union = pred_area + gt_area.t() - inter
        expected = torch.where(union > 0, inter / union, torch.zeros_like(inter))

        assert result.shape == (n, m)
        assert torch.equal(result, expected)

    @patch("rfdetr.evaluation.matching._MASK_IOU_CHUNK", 4)
    def test_resizes_mismatched_ground_truths_in_chunks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The unequal-grid path must never send more than one GT chunk to interpolation.

        Interpolation creates its float32 output before later IoU chunking can release it. Recording its input batch
        sizes therefore catches the allocation path that a value-only parity test cannot observe.
        """
        original_interpolate = torch.nn.functional.interpolate
        resized_batch_sizes: list[int] = []

        def record_interpolate(input: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            """Record the GT batch size passed to the external interpolation boundary.

            Examples:
                This closure needs the enclosing test's mutable observation list.

                >>> record_interpolate(torch.zeros(1, 1, 2, 2))  # doctest: +SKIP
                tensor(...)
            """
            resized_batch_sizes.append(input.shape[0])
            return original_interpolate(input, *args, **kwargs)

        monkeypatch.setattr("rfdetr.evaluation.matching.F.interpolate", record_interpolate)
        generator = torch.Generator().manual_seed(0)
        pred = torch.rand((2, 6, 6), generator=generator) > 0.5
        gt = torch.rand((9, 3, 3), generator=generator) > 0.5

        resized_gt = original_interpolate(gt.float().unsqueeze(1), size=(6, 6), mode="nearest").squeeze(1)
        pred_flat = pred.view(2, -1).float()
        gt_flat = resized_gt.view(9, -1).float()
        inter = torch.mm(pred_flat, gt_flat.t())
        union = pred_flat.sum(dim=1, keepdim=True) + gt_flat.sum(dim=1).unsqueeze(0) - inter
        expected = torch.where(union > 0, inter / union, torch.zeros_like(inter))

        result = _compute_mask_iou(pred, gt)

        assert resized_batch_sizes
        assert max(resized_batch_sizes) <= 4
        assert torch.equal(result, expected)

    @pytest.mark.gpu
    @_requires_cuda
    @pytest.mark.parametrize(
        ("m", "gt_size"),
        [
            pytest.param(2, (256, 256), id="equal-grid-gt-small"),
            pytest.param(256, (256, 256), id="equal-grid-gt-large"),
            pytest.param(256, (128, 128), id="unequal-grid-gt-large"),
        ],
    )
    def test_bounds_transient_cuda_peak_by_chunk_size(
        self, monkeypatch: pytest.MonkeyPatch, m: int, gt_size: tuple[int, int]
    ) -> None:
        """The boolean-to-float32 view of predictions AND ground truths is the allocation that OOMed real users
        validating segmentation at full image resolution (rf-detr#1084, rf-detr#1460): unbounded on either side, it
        scales with N x H x W or M x H x W regardless of how many rows are actually being compared at once. A class with
        a merely small GT count (``m=2``) is the common case; a densely annotated class making M comparable to N
        (``m=256``) is the case that OOMed on an 8 GB GPU when only predictions were chunked. The unequal-grid case also
        exercises the nearest-neighbor GT resize that must happen inside that same chunk bound.

        Pin the claim on the real CUDA peak, not on values, by calling the same function at a chunk size covering every
        row of both sides at once (the pre-fix shape) and at a small chunk size, and asserting the small one's transient
        allocation is markedly lower.
        """
        device = torch.device("cuda")
        n, h, w = 256, 256, 256
        pred = torch.rand((n, h, w), device=device) > 0.5
        gt = torch.rand((m, *gt_size), device=device) > 0.5

        def peak_extra_bytes(chunk_size: int) -> int:
            """Return transient CUDA bytes ``_compute_mask_iou`` uses beyond what it returns, at the given chunk size.

            Examples:
                This helper requires CUDA and state from the enclosing test.

                >>> peak_extra_bytes(8)  # doctest: +SKIP
                4723712
            """
            monkeypatch.setattr("rfdetr.evaluation.matching._MASK_IOU_CHUNK", chunk_size)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            out = _compute_mask_iou(pred, gt)
            torch.cuda.synchronize()
            extra = torch.cuda.max_memory_allocated() - torch.cuda.memory_allocated()
            del out
            return extra

        unchunked_extra = peak_extra_bytes(max(n, m))
        chunked_extra = peak_extra_bytes(8)

        assert chunked_extra < unchunked_extra // 4


# ---------------------------------------------------------------------------
# _match_sorted_iou_matrix
# ---------------------------------------------------------------------------


class TestMatchSortedIouMatrix:
    """Direct unit tests for the private _match_sorted_iou_matrix helper.

    Every other test in this file drives this function indirectly, through ``_match_single_class_segm``,
    ``_accumulate_bbox_class``, or ``build_matching_data``. These cases call it directly with small hand-built numpy IoU
    matrices, so a regression here is localized to this one function instead of surfacing only as a mismatch several
    call frames up.
    """

    @pytest.mark.parametrize("with_crowd", [False, True])
    def test_threshold_neighbors_and_contested_best_match(self, with_crowd: bool) -> None:
        """Reject the float32 value below 0.7, then accept equality even on a second-choice GT."""
        boundary = np.float32(0.7)
        below = np.nextafter(boundary, np.float32(0))
        above = np.nextafter(boundary, np.float32(1))
        overlaps = np.array([[below, 0], [above, 0], [0.9, boundary]], dtype=np.float32)
        crowd = np.array([False, False])
        if with_crowd:
            overlaps = np.column_stack((overlaps, np.zeros(3, dtype=np.float32)))
            crowd = np.array([False, False, True])

        matches, ignore, total_gt = _match_sorted_iou_matrix(overlaps, crowd, iou_threshold=0.7)

        np.testing.assert_array_equal(matches, [0, 1, 1])
        np.testing.assert_array_equal(ignore, [False, False, False])
        assert total_gt == 2

    @pytest.mark.parametrize(
        ("overlap", "threshold", "accepted"),
        [
            pytest.param(0.7, 0.7, True, id="exact-in-float32"),
            pytest.param(0.0, 1e-50, False, id="positive-threshold-must-not-become-zero"),
            pytest.param(1.0, 1.00000001, False, id="threshold-above-one"),
        ],
    )
    def test_regular_and_crowd_cutoffs_agree(self, overlap: float, threshold: float, accepted: bool) -> None:
        """Use the same cutoff for matching a regular target and ignoring a crowd detection."""
        overlaps = np.array([[overlap]], dtype=np.float32)

        regular = _match_rows_without_crowd(overlaps, threshold)
        crowd = _match_rows_with_crowd(overlaps, np.array([True]), threshold)

        assert regular[0].tolist() == [int(accepted)]
        assert crowd[1].tolist() == [accepted]

    def test_disjoint_and_matched_gts_split_into_tp_and_fp(self) -> None:
        """One detection with sufficient IoU is a TP; one with insufficient IoU is a FP.

        Two detections, each with its own GT (no competition between them), isolates the
        threshold comparison from the greedy claiming logic: row 0's IoU (0.9) clears the 0.5
        threshold against its own GT, row 1's IoU (0.1) does not clear it against its own GT.
        """
        iou_matrix_sorted = np.array([[0.9, 0.0], [0.0, 0.1]], dtype=np.float32)
        gt_crowd_np = np.zeros(2, dtype=np.bool_)

        matches, ignore, total_gt = _match_sorted_iou_matrix(iou_matrix_sorted, gt_crowd_np, iou_threshold=0.5)

        np.testing.assert_array_equal(matches, [1, 0])
        np.testing.assert_array_equal(ignore, [False, False])
        assert total_gt == 2

    def test_detection_matched_only_to_crowd_gt_is_ignored_not_fp(self) -> None:
        """A detection whose only sufficient-IoU GT is a crowd instance is ignored, not a FP.

        One detection, one crowd GT, IoU above threshold: the crowd-ignore branch must fire instead of the false-
        positive branch, and the crowd GT must not inflate total_gt.
        """
        iou_matrix_sorted = np.array([[0.9]], dtype=np.float32)
        gt_crowd_np = np.array([True], dtype=np.bool_)

        matches, ignore, total_gt = _match_sorted_iou_matrix(iou_matrix_sorted, gt_crowd_np, iou_threshold=0.5)

        np.testing.assert_array_equal(matches, [0])
        np.testing.assert_array_equal(ignore, [True])
        assert total_gt == 0

    def test_zero_gt_columns_raises_value_error(self) -> None:
        """An IoU matrix with no GT columns (m=0) raises ValueError, not a silent empty result.

        ``np.argmax`` on the per-detection IoU row is unconditional, so a matrix with zero columns fails inside the loop
        instead of returning early. Both call sites (``_accumulate_bbox_class``, ``_match_single_class_segm``) guard
        against calling this function when a class has no GT, so this test documents/locks the current contract rather
        than exercising a path either caller actually reaches.
        """
        iou_matrix_sorted = np.zeros((2, 0), dtype=np.float32)
        gt_crowd_np = np.zeros(0, dtype=np.bool_)

        with pytest.raises(ValueError, match="argmax of an empty sequence"):
            _match_sorted_iou_matrix(iou_matrix_sorted, gt_crowd_np, iou_threshold=0.5)

    def test_zero_pred_rows_returns_empty_arrays(self) -> None:
        """An IoU matrix with no prediction rows (n=0) returns empty arrays, unlike the m=0 case.

        The greedy loop iterates ``range(len(iou_matrix_sorted))``, which is 0 when there are no predictions, so the
        loop body — and the ``np.argmax`` call that raises for m=0 — never executes. ``total_gt`` is still computed from
        ``gt_crowd_np`` alone, so it is asserted against a non-trivial mix of crowd and non-crowd GTs rather than an
        all-non-crowd matrix.
        """
        iou_matrix_sorted = np.zeros((0, 2), dtype=np.float32)
        gt_crowd_np = np.array([False, True], dtype=np.bool_)

        matches, ignore, total_gt = _match_sorted_iou_matrix(iou_matrix_sorted, gt_crowd_np, iou_threshold=0.5)

        assert matches.shape == (0,)
        assert ignore.shape == (0,)
        assert total_gt == 1

    @pytest.mark.parametrize("seed", list(range(20)))
    def test_crowd_free_loop_agrees_with_general_loop(self, seed: int) -> None:
        """``_match_rows_without_crowd`` returns exactly what ``_match_rows_with_crowd`` returns on a crowd-free class.

        ``_match_sorted_iou_matrix`` picks between the two loops on ``gt_crowd_np.any()``, so no other test in this
        suite can observe the equivalence they are built on: a crowd-free input never reaches the general loop again.
        Each seed draws a dense IoU matrix with six times as many detections as GTs and matches at a 0.5 threshold, so
        GTs are contested and the crowd-free loop's fallback (its best GT already claimed by a higher-scoring
        detection) is reached instead of only its two shortcut branches — the assertion that every GT ends up claimed
        is what pins that contention down.
        """
        rng = np.random.default_rng(seed)
        iou_matrix_sorted = rng.uniform(0.0, 1.0, size=(24, 4)).astype(np.float32)
        gt_crowd_np = np.zeros(4, dtype=np.bool_)

        crowd_free = _match_rows_without_crowd(iou_matrix_sorted, iou_threshold=0.5)
        general = _match_rows_with_crowd(iou_matrix_sorted, gt_crowd_np, iou_threshold=0.5)

        np.testing.assert_array_equal(crowd_free[0], general[0])
        np.testing.assert_array_equal(crowd_free[1], general[1])
        assert crowd_free[2] == general[2]
        assert crowd_free[0].sum() == 4


# ---------------------------------------------------------------------------
# Mask rasterisation shared by the segm matcher tests and build_matching_data
# ---------------------------------------------------------------------------


def _masks_from_boxes(boxes: list[list[float]], height: int, width: int) -> torch.Tensor:
    """Rasterise integer-aligned xyxy boxes into a boolean mask stack.

    Lets the ``iou_type="segm"`` path be driven by the same geometry as the ``"bbox"`` path: for
    integer-aligned boxes the pixel-count mask IoU equals the box-area IoU exactly, so both paths
    see the same IoU matrix and any difference in the result comes from the ranking alone.

    Args:
        boxes: Rows of ``[x1, y1, x2, y2]`` in pixel coordinates.
        height: Height of each rasterised mask.
        width: Width of each rasterised mask.

    Returns:
        Boolean tensor of shape ``[len(boxes), height, width]``.

    Examples:
        >>> _masks_from_boxes([[0, 0, 2, 1]], height=1, width=4).int().tolist()
        [[[1, 1, 0, 0]]]
    """
    masks = torch.zeros(len(boxes), height, width, dtype=torch.bool)
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        masks[index, int(y1) : int(y2), int(x1) : int(x2)] = True
    return masks


def _reference_overlap(pred_boxes: torch.Tensor, gt_boxes: torch.Tensor, gt_crowd: torch.Tensor) -> torch.Tensor:
    """Return the pairwise COCO overlap: IoU, or intersection over prediction area for a crowd ground truth.

    Computed pair by pair in plain Python, so it shares no code with the matcher it checks.

    Examples:
        >>> pred, crowd = torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.tensor([[0.0, 0.0, 100.0, 10.0]])
        >>> round(_reference_overlap(pred, crowd, torch.tensor([False])).item(), 2)
        0.1
        >>> _reference_overlap(pred, crowd, torch.tensor([True])).item()
        1.0
    """
    overlap = torch.zeros(len(pred_boxes), len(gt_boxes))
    for i, (px0, py0, px1, py1) in enumerate(pred_boxes.tolist()):
        for j, (gx0, gy0, gx1, gy1) in enumerate(gt_boxes.tolist()):
            inter = max(min(px1, gx1) - max(px0, gx0), 0) * max(min(py1, gy1) - max(py0, gy0), 0)
            pred_area = (px1 - px0) * (py1 - py0)
            union = pred_area if gt_crowd[j] else pred_area + (gx1 - gx0) * (gy1 - gy0) - inter
            overlap[i, j] = inter / union if union > 0 else 0.0
    return overlap


def _reference_greedy_match(
    order: list[int], iou_matrix: torch.Tensor, gt_crowd: torch.Tensor, iou_threshold: float
) -> tuple[np.ndarray, np.ndarray, int]:
    """Naive, independently-written greedy matcher used as a ground-truth oracle.

    Reimplements the COCO greedy-matching contract directly from spec with plain Python loops and
    no shared code with ``_match_single_class_segm``/``_match_sorted_iou_matrix`` (no numpy
    vectorization, no hoisted crowd mask) — a divergence in the optimized/numpy-ported
    implementation (e.g. a tie-break or crowd-handling regression) will disagree with this
    reference instead of silently agreeing with itself. Module-level because it is shared by
    ``TestMatchSingleClassSegm`` (segm path, one class at a time) and
    ``TestBuildMatchingDataBboxDifferential`` (bbox path, one class-slice at a time).

    Args:
        order: Detection indices into ``iou_matrix``'s rows, in descending-score order.
        iou_matrix: Pairwise overlap from ``_reference_overlap``, ``[n_preds, n_gt]``, rows in original
            (unsorted) order.
        gt_crowd: Bool tensor ``[n_gt]``, ``True`` for crowd instances.
        iou_threshold: Minimum IoU to count as a positive match.

    Returns:
        Tuple ``(matches, ignore, total_gt)`` aligned to ``order``.

    Examples:
        >>> order = [0, 1]
        >>> iou_matrix = torch.tensor([[0.9, 0.0], [0.0, 0.9]])
        >>> gt_crowd = torch.zeros(2, dtype=torch.bool)
        >>> matches, ignore, total_gt = _reference_greedy_match(order, iou_matrix, gt_crowd, 0.5)
        >>> matches.tolist()
        [1, 1]
        >>> total_gt
        2
    """
    n_gt = iou_matrix.shape[1]
    gt_matched = [False] * n_gt
    matches = np.zeros(len(order), dtype=np.int64)
    ignore = np.zeros(len(order), dtype=np.bool_)
    for out_i, orig_i in enumerate(order):
        best_iou, best_gt = -1.0, -1
        for j in range(n_gt):
            if gt_crowd[j] or gt_matched[j]:
                continue
            iou = float(iou_matrix[orig_i, j])
            if iou > best_iou:
                best_iou, best_gt = iou, j
        if best_gt != -1 and best_iou >= iou_threshold:
            matches[out_i] = 1
            gt_matched[best_gt] = True
            continue
        for j in range(n_gt):
            if gt_crowd[j] and float(iou_matrix[orig_i, j]) >= iou_threshold:
                ignore[out_i] = True
                break
    total_gt = int((~gt_crowd.numpy()).sum())
    return matches, ignore, total_gt


# ---------------------------------------------------------------------------
# _match_single_class_segm
# ---------------------------------------------------------------------------


class TestMatchSingleClassSegm:
    """Unit tests for the private _match_single_class_segm helper.

    Cases are written as xyxy boxes and rasterised with ``_masks_from_boxes``, because for integer-aligned boxes the
    pixel-count mask IoU equals the box-area IoU exactly — the expected IoU of each case can be read straight off the
    coordinates. ``test_uses_mask_overlap_not_bounding_box`` is the deliberate exception, and builds masks that no box
    could describe.
    """

    #: Side of the square canvas every box below is rasterised onto — larger than any coordinate used.
    _CANVAS = 64

    @classmethod
    def _mask(cls, *coords: float) -> torch.Tensor:
        """Return a [1, H, W] boolean mask covering the single xyxy box *coords*."""
        return _masks_from_boxes([list(coords)], cls._CANVAS, cls._CANVAS)

    @classmethod
    def _masks(cls, *rows: list[float]) -> torch.Tensor:
        """Return an [N, H, W] boolean mask stack from a sequence of [x1,y1,x2,y2] rows."""
        return _masks_from_boxes(list(rows), cls._CANVAS, cls._CANVAS)

    @staticmethod
    def _random_boxes(count: int, canvas: int) -> torch.Tensor:
        """Return *count* random integer-aligned xyxy boxes that fit inside a *canvas*-square image."""
        top_left = torch.randint(0, canvas // 2, (count, 2))
        extent = torch.randint(1, canvas // 2 + 1, (count, 2))
        return torch.cat([top_left, top_left + extent], dim=1).float()

    def _run(
        self,
        pred_scores: torch.Tensor,
        pred_masks: torch.Tensor,
        gt_masks: torch.Tensor,
        gt_crowd: torch.Tensor | None = None,
        iou_threshold: float = 0.5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Run the matcher, defaulting every GT to non-crowd."""
        if gt_crowd is None:
            gt_crowd = torch.zeros(len(gt_masks), dtype=torch.bool)
        return _match_single_class_segm(pred_scores, pred_masks, gt_masks, gt_crowd, iou_threshold)

    @pytest.mark.parametrize(
        ("pred_box", "gt_box", "expected_match"),
        [
            pytest.param([0, 0, 10, 10], [0, 0, 10, 10], 1, id="perfect-overlap-is-tp"),
            pytest.param([0, 0, 10, 10], [50, 50, 60, 60], 0, id="disjoint-is-fp"),
            # adjacent boxes (area 50 vs 40) share no pixel: IoU 0 < threshold
            pytest.param([0, 0, 5, 10], [6, 0, 10, 10], 0, id="below-threshold-is-fp"),
        ],
    )
    def test_single_pair_match_outcome(self, pred_box: list[float], gt_box: list[float], expected_match: int) -> None:
        """One prediction against one GT mask is a TP only when IoU reaches the threshold; it is never ignored."""
        scores = torch.tensor([0.9])
        _, matches, ignore, total_gt = self._run(scores, self._mask(*pred_box), self._mask(*gt_box))
        assert matches[0] == expected_match
        assert not ignore[0]
        assert total_gt == 1

    def test_greedy_matching_higher_score_wins(self) -> None:
        """When two predictions compete for one GT, the higher-score pred wins."""
        # Sorted descending: [0.9, 0.5] -> first gets TP, second gets FP.
        scores = torch.tensor([0.5, 0.9])
        preds = self._masks([0, 0, 10, 10], [0, 0, 10, 10])
        gt = self._mask(0, 0, 10, 10)
        scores_out, matches, _, _ = self._run(scores, preds, gt)
        assert list(scores_out) == pytest.approx([0.9, 0.5])
        assert matches[0] == 1  # highest score -> TP
        assert matches[1] == 0  # lower score -> FP

    def test_crowd_gt_match_is_ignored_not_fp(self) -> None:
        """A detection matched to a crowd GT is ignored, not a false positive."""
        scores = torch.tensor([0.9])
        mask = self._mask(0, 0, 10, 10)
        gt_crowd = torch.tensor([True])
        _, matches, ignore, total_gt = self._run(scores, mask, mask, gt_crowd=gt_crowd)
        assert matches[0] == 0  # not TP
        assert ignore[0]  # ignored -> not counted as FP
        assert total_gt == 0  # crowd GT excluded from denominator

    def test_mixed_crowd_only_non_crowd_in_total_gt(self) -> None:
        """Only non-crowd instances contribute to total_gt."""
        scores = torch.tensor([0.9])
        pred = self._mask(0, 0, 5, 5)  # overlaps neither GT significantly
        gt_masks = self._masks([0, 0, 10, 10], [20, 20, 30, 30])
        gt_crowd = torch.tensor([False, True])  # second GT is crowd
        _, _, _, total_gt = self._run(scores, pred, gt_masks, gt_crowd=gt_crowd)
        assert total_gt == 1

    def test_scores_returned_in_descending_order(self) -> None:
        """Output scores must be sorted in descending order."""
        scores = torch.tensor([0.3, 0.9, 0.6])
        preds = self._masks([0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50])
        gt = self._mask(20, 20, 30, 30)
        scores_out, _, _, _ = self._run(scores, preds, gt)
        assert list(scores_out) == pytest.approx([0.9, 0.6, 0.3])

    def test_uses_mask_overlap_not_bounding_box(self) -> None:
        """Matching is driven by pixel overlap, not by the region the masks span.

        Two interleaved comb masks share no pixel at all (mask IoU 0.0), yet the boxes bounding them overlap at exactly
        the 0.5 threshold — geometry that a box-area proxy would score as a TP and true mask overlap scores as a FP.
        This is the one case in the class whose masks are built directly rather than rasterised from boxes, because no
        box can describe them.
        """
        pred = torch.zeros(1, 4, 4, dtype=torch.bool)
        pred[0, :, ::2] = True  # columns 0 and 2 -> bounding box (0, 0, 3, 4)
        gt = ~pred  # columns 1 and 3 -> bounding box (1, 0, 4, 4), box IoU 8/16 = 0.5
        scores = torch.tensor([0.9])
        _, matches, ignore, total_gt = self._run(scores, pred, gt)
        assert matches[0] == 0
        assert not ignore[0]
        assert total_gt == 1

    def test_greedy_loop_does_not_sync_a_tensor_per_detection(self) -> None:
        """Regression test for #416: the per-detection greedy loop must not force one device-to-host tensor sync
        (``Tensor.__bool__``) per detection, and the numpy-ported matching output must agree with an independent
        reference implementation of the same algorithm at scale (matches/ignore/total_gt) — the sync-count assert alone
        cannot catch a logic regression in the torch->numpy port (e.g. a tie-break or crowd-handling change).

        The geometry is random but integer-aligned, so ``_reference_overlap`` over the source boxes reproduces the mask
        IoU the matcher computes exactly, and the oracle stays independent of ``_compute_mask_iou``.
        """
        n, m, canvas = 50, 10, 32
        scores = torch.rand(n)
        pred_boxes = self._random_boxes(n, canvas)
        gt_boxes = self._random_boxes(m, canvas)
        pred_masks = _masks_from_boxes(pred_boxes.tolist(), canvas, canvas)
        gt_masks = _masks_from_boxes(gt_boxes.tolist(), canvas, canvas)
        gt_crowd = torch.zeros(m, dtype=torch.bool)
        gt_crowd[:3] = True  # exercise the crowd/ignore branch at scale, not just n<=3 cases

        call_count = 0
        orig_bool = torch.Tensor.__bool__

        def counting_bool(self: torch.Tensor) -> bool:
            nonlocal call_count
            call_count += 1
            return orig_bool(self)

        with patch.object(torch.Tensor, "__bool__", counting_bool):
            scores_out, matches, ignore, total_gt = self._run(scores, pred_masks, gt_masks, gt_crowd=gt_crowd)

        assert call_count < n, (
            f"_match_single_class_segm triggered {call_count} tensor->bool syncs for n={n} "
            "detections; expected O(1) syncs, not O(n) — the greedy loop should operate "
            "on host data, not per-iteration device tensor comparisons"
        )

        order = torch.argsort(scores, descending=True).tolist()
        iou_matrix = _reference_overlap(pred_boxes, gt_boxes, gt_crowd)
        ref_matches, ref_ignore, ref_total_gt = _reference_greedy_match(order, iou_matrix, gt_crowd, 0.5)
        assert list(scores_out) == pytest.approx(scores[order].tolist())
        assert np.array_equal(matches, ref_matches)
        assert np.array_equal(ignore, ref_ignore)
        assert total_gt == ref_total_gt


# ---------------------------------------------------------------------------
# build_matching_data
# ---------------------------------------------------------------------------

# Order-sensitive geometry: two overlapping GTs; the narrow detection reaches only GT-A, the wide one reaches either.
#     IoU(narrow, GT-A) = 0.700    IoU(narrow, GT-B) = 0.133    IoU(wide, GT-A) = 0.667    IoU(wide, GT-B) = 0.538
# Narrow ranked first -> two TPs (narrow claims A, wide falls back to B); wide first -> one TP (it claims A, B is out of
# the narrow detection's reach).
_ORDER_SENSITIVE_GT_BOXES = [[0, 0, 100, 10], [50, 0, 150, 10]]
_NARROW_PRED_BOX = [0, 0, 70, 10]
_WIDE_PRED_BOX = [20, 0, 120, 10]
# Padding overlapping neither GT; pushes the detection count past the ~32-element cutoff where torch's default
# (unstable) sort permutes tied scores.
_FILLER_PRED_BOX = [200, 0, 210, 10]
_NUM_FILLER_PREDS = 38
_ORDER_SENSITIVE_MASK_SIZE = (10, 210)


class TestBuildMatchingData:
    """Unit tests for build_matching_data()."""

    @staticmethod
    def _make_pred(
        boxes: list,
        scores: list,
        labels: list,
        masks: torch.Tensor | None = None,
        scores_dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        d: dict[str, torch.Tensor] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor(scores, dtype=scores_dtype),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if masks is not None:
            d["masks"] = masks
        return d

    @staticmethod
    def _make_target(
        boxes: list, labels: list, iscrowd: list | None = None, masks: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        d: dict[str, torch.Tensor] = {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        }
        if iscrowd is not None:
            d["iscrowd"] = torch.tensor(iscrowd, dtype=torch.int64)
        if masks is not None:
            d["masks"] = masks
        return d

    def test_output_has_required_keys(self) -> None:
        """Every class entry must contain scores, matches, ignore, total_gt."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([[0, 0, 10, 10]], [0])
        result = build_matching_data([pred], [target])
        assert 0 in result
        assert set(result[0].keys()) == {"scores", "matches", "ignore", "total_gt"}

    @pytest.mark.parametrize(
        ("gt_box", "expected_match"),
        [
            pytest.param([0, 0, 10, 10], 1, id="identical-box-is-tp"),
            pytest.param([50, 50, 60, 60], 0, id="disjoint-box-is-fp"),
        ],
    )
    def test_single_box_match_outcome(self, gt_box: list[float], expected_match: int) -> None:
        """A pred box identical to the GT box is a TP; one with no overlap is a FP; the GT is counted either way."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([gt_box], [0])
        result = build_matching_data([pred], [target])
        assert result[0]["matches"][0] == expected_match
        assert result[0]["total_gt"] == 1

    @pytest.mark.parametrize("iou_type", ["bbox", "segm"])
    @pytest.mark.parametrize("with_crowd", [False, True])
    def test_exact_iou_threshold_is_inclusive_with_or_without_crowd(self, iou_type: str, with_crowd: bool) -> None:
        """A 7 by 10 detection inside a 10 by 10 target matches at 0.7 regardless of a distant crowd."""
        boxes = [[0.0, 0.0, 7.0, 10.0]]
        targets = [[0.0, 0.0, 10.0, 10.0]]
        if with_crowd:
            targets.append([20.0, 0.0, 30.0, 10.0])
        pred = self._make_pred(boxes, [0.9], [0], masks=_masks_from_boxes(boxes, height=10, width=30))
        target = self._make_target(
            targets,
            [0] * len(targets),
            iscrowd=[0, 1] if with_crowd else [0],
            masks=_masks_from_boxes(targets, height=10, width=30),
        )

        result = build_matching_data([pred], [target], iou_threshold=0.7, iou_type=iou_type)[0]

        np.testing.assert_array_equal(result["matches"], [1])
        np.testing.assert_array_equal(result["ignore"], [False])
        assert result["total_gt"] == 1

    @pytest.mark.parametrize(
        ("target_boxes", "iscrowd"),
        [
            pytest.param([[0.0, 0.0, 0.0, 10.0]], [0], id="no-crowd"),
            pytest.param([[0.0, 0.0, 0.0, 10.0], [20.0, 0.0, 30.0, 10.0]], [0, 1], id="distant-crowd"),
        ],
    )
    def test_undefined_box_iou_stays_unmatched(self, target_boxes: list[list[float]], iscrowd: list[int]) -> None:
        """Zero-area boxes do not match at positive IoU, with or without a distant crowd."""
        pred = self._make_pred([[0.0, 0.0, 0.0, 10.0]], [0.9], [0])
        target = self._make_target(target_boxes, [0] * len(target_boxes), iscrowd=iscrowd)

        result = build_matching_data([pred], [target], iou_threshold=0.7)[0]

        np.testing.assert_array_equal(result["matches"], [0])
        np.testing.assert_array_equal(result["ignore"], [False])
        assert result["total_gt"] == 1

    def test_no_predictions_records_total_gt_only(self) -> None:
        """With no preds for a class, total_gt is recorded but scores list is empty."""
        pred = self._make_pred([], [], [])
        target = self._make_target([[0, 0, 10, 10]], [0])
        result = build_matching_data([pred], [target])
        assert result[0]["total_gt"] == 1
        assert len(result[0]["scores"]) == 0

    def test_no_gts_all_predictions_are_fp(self) -> None:
        """With no GTs for a class, all predictions are FP and total_gt is 0."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([], [])
        result = build_matching_data([pred], [target])
        assert result[0]["matches"][0] == 0
        assert result[0]["total_gt"] == 0

    def test_multi_class_results_are_separated(self) -> None:
        """Two classes in the same image must be tracked independently."""
        pred = self._make_pred([[0, 0, 10, 10], [20, 20, 30, 30]], [0.9, 0.8], [0, 1])
        target = self._make_target([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 1])
        result = build_matching_data([pred], [target])
        assert result[0]["matches"][0] == 1
        assert result[1]["matches"][0] == 1
        assert result[0]["total_gt"] == 1
        assert result[1]["total_gt"] == 1

    def test_bbox_iou_is_computed_once_per_image(self, mocker) -> None:
        """BBox matching shares one image-wide IoU matrix while preserving class-local matches."""
        pred = self._make_pred(
            [[0, 0, 10, 10], [0, 0, 10, 10], [40, 40, 50, 50]],
            [0.8, 0.95, 0.9],
            [0, 1, 0],
        )
        target = self._make_target([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 1])

        box_iou_spy = mocker.patch("rfdetr.evaluation.matching.box_iou", wraps=box_iou)

        result = build_matching_data([pred], [target])

        box_iou_spy.assert_called_once_with(pred["boxes"], target["boxes"])
        np.testing.assert_allclose(result[0]["scores"], [0.9, 0.8], rtol=1e-6)
        np.testing.assert_array_equal(result[0]["matches"], [0, 1])
        np.testing.assert_array_equal(result[1]["matches"], [0])
        assert result[0]["total_gt"] == 1
        assert result[1]["total_gt"] == 1

    @pytest.mark.parametrize("iou_type", ["bbox", "segm"])
    def test_tied_scores_ranked_in_input_order(self, iou_type: str) -> None:
        """Detections tied on score are ranked in input order on the bbox path and the segm path alike.

        The two paths ran through one matcher before the per-image IoU matrix was introduced, so
        they broke ties identically; they must still agree afterwards. This is the scenario that
        makes a divergence visible: 40 same-class detections, the two order-sensitive ones tied at
        0.5 and the padding scoring above them, which places the tie group where ``torch.argsort``'s
        default unstable sort reverses it and ``np.argsort(kind="stable")`` does not. Ranked in
        input order the narrow detection claims GT-A and the wide one falls back to GT-B; reversed,
        the wide detection takes GT-A and the narrow one is left with a GT it cannot reach.
        """
        boxes = [_NARROW_PRED_BOX, _WIDE_PRED_BOX, *([_FILLER_PRED_BOX] * _NUM_FILLER_PREDS)]
        scores = [0.5, 0.5, *([0.9] * _NUM_FILLER_PREDS)]
        pred = self._make_pred(
            boxes,
            scores,
            [0] * len(scores),
            masks=_masks_from_boxes(boxes, *_ORDER_SENSITIVE_MASK_SIZE),
        )
        target = self._make_target(
            _ORDER_SENSITIVE_GT_BOXES,
            [0, 0],
            masks=_masks_from_boxes(_ORDER_SENSITIVE_GT_BOXES, *_ORDER_SENSITIVE_MASK_SIZE),
        )

        result = build_matching_data([pred], [target], iou_type=iou_type)

        # Output is in descending-score order, so the higher-scoring padding comes first.
        np.testing.assert_array_equal(result[0]["matches"], [0] * _NUM_FILLER_PREDS + [1, 1])
        assert result[0]["total_gt"] == 2

    def test_near_tied_float64_scores_ranked_at_full_precision(self) -> None:
        """Float64 scores that collapse onto one float32 value still rank by their full precision.

        ``0.50000001`` and ``0.50000002`` are distinct in float64 and the same number in float32, so
        casting to float32 before the ranking hands greedy priority to whichever detection came
        first in the input instead of to the higher-scoring one. Here the wide detection is first in
        the input but scores lower: ranked at full precision the narrow detection claims GT-A and
        the wide one falls back to GT-B, while a collapsed ranking gives GT-A to the wide detection
        and leaves the narrow one nothing to match. The returned scores stay float32 either way —
        only the ordering is allowed to see the caller's dtype.
        """
        boxes = [_WIDE_PRED_BOX, _NARROW_PRED_BOX, *([_FILLER_PRED_BOX] * _NUM_FILLER_PREDS)]
        scores = [0.50000001, 0.50000002, *([0.5] * _NUM_FILLER_PREDS)]
        pred = self._make_pred(boxes, scores, [0] * len(scores), scores_dtype=torch.float64)
        target = self._make_target(_ORDER_SENSITIVE_GT_BOXES, [0, 0])

        result = build_matching_data([pred], [target])

        np.testing.assert_array_equal(result[0]["matches"], [1, 1, *([0] * _NUM_FILLER_PREDS)])
        assert result[0]["scores"].dtype == np.float32

    def test_multi_image_batch_accumulates(self) -> None:
        """Two-image batch must concatenate scores and sum total_gt."""
        pred1 = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target1 = self._make_target([[0, 0, 10, 10]], [0])
        pred2 = self._make_pred([[50, 50, 60, 60]], [0.8], [0])
        target2 = self._make_target([[50, 50, 60, 60]], [0])
        result = build_matching_data([pred1, pred2], [target1, target2])
        assert len(result[0]["scores"]) == 2
        assert result[0]["total_gt"] == 2

    def test_crowd_gt_excluded_from_total_and_detection_ignored(self) -> None:
        """A pred matched to a crowd GT must be ignored; crowd GT not counted."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([[0, 0, 10, 10]], [0], iscrowd=[1])
        result = build_matching_data([pred], [target])
        assert result[0]["total_gt"] == 0
        assert result[0]["ignore"][0]
        assert result[0]["matches"][0] == 0

    def test_mixed_crowd_non_crowd_gts(self) -> None:
        """Pred matched to non-crowd GT is TP; crowd GT not counted in total_gt."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([[0, 0, 10, 10], [20, 20, 30, 30]], [0, 0], iscrowd=[0, 1])
        result = build_matching_data([pred], [target])
        assert result[0]["total_gt"] == 1
        assert result[0]["matches"][0] == 1
        assert not result[0]["ignore"][0]

    @pytest.mark.parametrize("iou_type", ["bbox", "segm"])
    @pytest.mark.parametrize(
        ("pred_box", "ignored"),
        [
            # IoU with the 60x60 crowd is only 100 / 3600, but the whole detection lies inside it.
            pytest.param([10, 10, 20, 20], True, id="inside-crowd"),
            pytest.param([55, 0, 65, 10], True, id="half-inside"),
            pytest.param([56, 0, 66, 10], False, id="less-than-half-inside"),
            pytest.param([62, 0, 64, 10], False, id="outside"),
            pytest.param([20, 20, 20, 30], False, id="no-area"),
        ],
    )
    def test_crowd_overlap_is_measured_against_the_detection(
        self, pred_box: list[int], ignored: bool, iou_type: str
    ) -> None:
        """COCO ignores a detection when enough of it lies in the crowd, however large the crowd is."""
        pred = self._make_pred([pred_box], [0.9], [0])
        target = self._make_target([[0, 0, 60, 60]], [0], iscrowd=[1])
        pred["masks"] = _masks_from_boxes([pred_box], 66, 66)
        target["masks"] = _masks_from_boxes([[0, 0, 60, 60]], 66, 66)

        result = build_matching_data([pred], [target], iou_type=iou_type)

        assert result[0]["ignore"].tolist() == [ignored]
        assert result[0]["matches"].tolist() == [0]
        assert result[0]["total_gt"] == 0

    def test_crowd_overlap_of_masks_ignores_empty_part_of_crowd_box(self) -> None:
        """A detection inside the box of an L-shaped crowd but outside its mask is not ignored."""
        pred = self._make_pred([[40, 10, 50, 20]], [0.9], [0])
        target = self._make_target([[0, 0, 60, 60]], [0], iscrowd=[1])
        pred["masks"] = _masks_from_boxes([[40, 10, 50, 20]], 66, 66)
        target["masks"] = _masks_from_boxes([[0, 0, 20, 60]], 66, 66) | _masks_from_boxes([[0, 40, 60, 60]], 66, 66)

        result = build_matching_data([pred], [target], iou_type="segm")

        assert result[0]["ignore"].tolist() == [False]

    @pytest.mark.parametrize("iou_type", ["bbox", "segm"])
    def test_crowd_overlap_does_not_change_regular_ground_truths(self, iou_type: str) -> None:
        """A detection inside a much larger regular object stays a false positive."""
        pred = self._make_pred([[10, 10, 20, 20]], [0.9], [0])
        target = self._make_target([[0, 0, 60, 60], [62, 62, 66, 66]], [0, 0], iscrowd=[0, 1])
        pred["masks"] = _masks_from_boxes([[10, 10, 20, 20]], 66, 66)
        target["masks"] = _masks_from_boxes([[0, 0, 60, 60], [62, 62, 66, 66]], 66, 66)

        result = build_matching_data([pred], [target], iou_type=iou_type)

        assert result[0]["ignore"].tolist() == [False]
        assert result[0]["matches"].tolist() == [0]
        assert result[0]["total_gt"] == 1

    @pytest.mark.gpu
    @_requires_cuda
    @pytest.mark.parametrize(
        ("iou_type", "box_device"),
        [
            pytest.param("bbox", "cuda", id="bbox-cuda"),
            pytest.param("segm", "cuda", id="segm-cuda-boxes"),
            pytest.param("segm", "cpu", id="segm-cpu-boxes"),
        ],
    )
    def test_cpu_crowd_flags_apply_to_cuda_overlaps(self, iou_type: str, box_device: str) -> None:
        """CPU crowd flags ignore a detection inside the crowd when overlap uses GPU tensors."""
        pred = self._make_pred([[10, 10, 20, 20]], [0.9], [0], _masks_from_boxes([[10, 10, 20, 20]], 66, 66))
        target = self._make_target([[0, 0, 60, 60]], [0], masks=_masks_from_boxes([[0, 0, 60, 60]], 66, 66))
        pred, target = (
            {name: value.to(box_device if name == "boxes" else "cuda") for name, value in side.items()}
            for side in (pred, target)
        )
        target["iscrowd"] = torch.tensor([1])

        result = build_matching_data([pred], [target], iou_type=iou_type)

        assert result[0]["ignore"].tolist() == [True]

    def test_segmentation_crowd_ignores_placeholder_box_device(self) -> None:
        """Segmentation matching uses CPU masks and crowd flags even with unused meta boxes."""
        pred = self._make_pred([[10, 10, 20, 20]], [0.9], [0], _masks_from_boxes([[10, 10, 20, 20]], 66, 66))
        target = self._make_target(
            [[0, 0, 60, 60]], [0], masks=_masks_from_boxes([[0, 0, 60, 60]], 66, 66), iscrowd=[1]
        )
        pred["boxes"] = pred["boxes"].to("meta")
        target["boxes"] = target["boxes"].to("meta")

        result = build_matching_data([pred], [target], iou_type="segm")

        assert result[0]["ignore"].tolist() == [True]
        assert result[0]["total_gt"] == 0

    def test_crowd_overlap_of_half_precision_boxes_does_not_overflow(self) -> None:
        """The area of a 500x500 box does not fit float16; the detection must still be ignored."""
        pred = self._make_pred([[0, 0, 500, 500]], [0.9], [0])
        target = self._make_target([[0, 0, 2000, 2000]], [0], iscrowd=[1])
        pred["boxes"] = pred["boxes"].half()
        target["boxes"] = target["boxes"].half()

        assert build_matching_data([pred], [target])[0]["ignore"].tolist() == [True]

    @_requires_pycocotools
    @pytest.mark.parametrize("iou_type", ["bbox", "segm"])
    @pytest.mark.parametrize("seed", range(10))
    def test_crowd_ignores_agree_with_pycocotools(self, seed: int, iou_type: str) -> None:
        """Every detection of a crowd-only image is ignored exactly when pycocotools' crowd overlap reaches 0.5."""
        from pycocotools import mask as coco_mask

        rng = np.random.default_rng(seed)
        size = 80
        pred_corner, crowd_corner = rng.integers(0, 72, (30, 2)), rng.integers(0, 40, (3, 2))
        pred_boxes = np.concatenate([pred_corner, np.minimum(pred_corner + rng.integers(1, 24, (30, 2)), size)], axis=1)
        crowd_boxes = np.concatenate([crowd_corner, crowd_corner + rng.integers(20, 40, (3, 2))], axis=1)
        scores = np.linspace(0.9, 0.1, 30)
        pred = self._make_pred(pred_boxes.tolist(), scores.tolist(), [0] * 30)
        target = self._make_target(crowd_boxes.tolist(), [0] * 3, iscrowd=[1] * 3)
        pred["masks"] = _masks_from_boxes(pred_boxes.tolist(), size, size)
        target["masks"] = _masks_from_boxes(crowd_boxes.tolist(), size, size)
        if iou_type == "bbox":
            sides = [np.concatenate([b[:, :2], b[:, 2:] - b[:, :2]], axis=1) for b in (pred_boxes, crowd_boxes)]
            detections, crowds = (side.astype(np.float64) for side in sides)
        else:
            detections, crowds = (
                coco_mask.encode(np.asfortranarray(side["masks"].permute(1, 2, 0).numpy().astype(np.uint8)))
                for side in (pred, target)
            )
        expected = coco_mask.iou(detections, crowds, [1] * 3).max(axis=1) >= 0.5

        result = build_matching_data([pred], [target], iou_type=iou_type)

        assert 0 < expected.sum() < len(expected), "the batch must hold both outcomes"
        assert result[0]["ignore"].tolist() == expected.tolist()

    def test_segmentation_iou_type_identical_masks(self) -> None:
        """iou_type='segm' path with identical masks must yield a TP."""
        mask = torch.ones(1, 8, 8, dtype=torch.bool)
        pred = {
            "boxes": torch.zeros(1, 4),
            "scores": torch.tensor([0.9]),
            "labels": torch.tensor([0]),
            "masks": mask,
        }
        target = {
            "boxes": torch.zeros(1, 4),
            "labels": torch.tensor([0]),
            "masks": mask,
        }
        result = build_matching_data([pred], [target], iou_type="segm")
        assert result[0]["matches"][0] == 1
        assert result[0]["total_gt"] == 1

    @pytest.mark.parametrize("strided_side", ["predictions", "targets", "both"])
    @patch("rfdetr.evaluation.matching._MASK_IOU_CHUNK", 1)
    def test_segmentation_matches_noncontiguous_masks(self, strided_side: str) -> None:
        """Strided masks yield the same ordered matches across chunk boundaries."""
        gt_masks = torch.zeros((2, 6, 5), dtype=torch.bool)
        gt_masks[0, :2, :3] = True
        gt_masks[1, 3:5, 2:] = True
        false_positive = _bool_mask(6, 5, slice(4, 6), slice(0, 2))
        pred_masks = torch.cat((gt_masks, false_positive))
        if strided_side in ("predictions", "both"):
            pred_masks = pred_masks.transpose(1, 2).contiguous().transpose(1, 2)
            assert not pred_masks.is_contiguous()
        if strided_side in ("targets", "both"):
            gt_masks = gt_masks.transpose(1, 2).contiguous().transpose(1, 2)
            assert not gt_masks.is_contiguous()

        pred = self._make_pred(
            [[0, 0, 3, 2], [2, 3, 5, 5], [0, 4, 2, 6]],
            [0.7, 0.95, 0.8],
            [0, 0, 0],
        )
        target = self._make_target([[0, 0, 3, 2], [2, 3, 5, 5]], [0, 0])
        pred["masks"] = pred_masks
        target["masks"] = gt_masks

        result = build_matching_data([pred], [target], iou_type="segm")[0]

        assert result["matches"].tolist() == [1, 0, 1]
        assert result["ignore"].tolist() == [False, False, False]
        assert result["total_gt"] == 2

    def test_segmentation_missing_masks_raises_value_error(self) -> None:
        """iou_type='segm' without masks must raise ValueError."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([[0, 0, 10, 10]], [0])
        with pytest.raises(ValueError, match="masks"):
            build_matching_data([pred], [target], iou_type="segm")

    def test_class_only_in_predictions_is_tracked_as_fp(self) -> None:
        """A class seen only in predictions (no GT) must appear in output as FP."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [99])
        target = self._make_target([[0, 0, 10, 10]], [0])
        result = build_matching_data([pred], [target])
        assert 99 in result
        assert result[99]["total_gt"] == 0
        assert result[99]["matches"][0] == 0

    def test_crowd_gt_without_predictions_is_not_counted(self) -> None:
        """Crowd GTs of a class with no predictions must stay out of total_gt."""
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target(
            [[0, 0, 10, 10], [50, 50, 60, 60], [70, 70, 80, 80]],
            [0, 7, 7],
            iscrowd=[0, 1, 0],
        )
        result = build_matching_data([pred], [target])
        assert result[7]["total_gt"] == 1
        assert len(result[7]["scores"]) == 0
        assert result[0]["total_gt"] == 1

    @pytest.mark.parametrize(
        ("pred_args", "gt_boxes", "gt_labels", "iscrowd"),
        [
            pytest.param(
                ([[0, 0, 10, 10]], [0.9], [0]),
                [[0, 0, 10, 10], [50, 50, 60, 60]],
                [0, 7],
                [0],
                id="shorter-than-labels",
            ),
            # no labels and no predictions: nothing to loop over, yet the mismatch must still be rejected
            pytest.param(([], [], []), [], [], [1], id="image-without-classes"),
        ],
    )
    def test_iscrowd_length_mismatch_raises(
        self, pred_args: tuple[list, list, list], gt_boxes: list, gt_labels: list, iscrowd: list
    ) -> None:
        """An ``iscrowd`` that does not line up with ``labels`` must be rejected, not counted."""
        pred = self._make_pred(*pred_args)
        target = self._make_target(gt_boxes, gt_labels, iscrowd=iscrowd)
        with pytest.raises(ValueError, match="one entry per GT label"):
            build_matching_data([pred], [target])

    @pytest.mark.parametrize(
        "iscrowd",
        [
            pytest.param(torch.zeros(2, 1, dtype=torch.int64), id="column-vector"),
            pytest.param(torch.tensor(0, dtype=torch.int64), id="scalar"),
        ],
    )
    def test_iscrowd_with_wrong_rank_raises(self, iscrowd: torch.Tensor) -> None:
        """An ``iscrowd`` of the right length but the wrong rank must be rejected, not silently applied.

        A ``[M, 1]`` tensor passes a length-only check, and then every row is a non-empty list and therefore truthy, so
        each GT of a class without predictions would drop out of ``total_gt``.
        """
        pred = self._make_pred([[0, 0, 10, 10]], [0.9], [0])
        target = self._make_target([[0, 0, 10, 10], [50, 50, 60, 60]], [0, 7])
        target["iscrowd"] = iscrowd
        with pytest.raises(ValueError, match="one entry per GT label"):
            build_matching_data([pred], [target])

    @pytest.mark.parametrize("num_classes", [40, 80])
    @pytest.mark.parametrize(
        ("with_preds", "with_gts", "expected_matches", "expected_total_gt"),
        [
            pytest.param(True, True, [1], 1, id="preds-and-gts"),
            pytest.param(False, True, [], 1, id="gt-only-classes"),
            pytest.param(True, False, [0], 0, id="pred-only-classes"),
        ],
    )
    def test_does_not_sync_a_tensor_per_class(
        self, num_classes: int, with_preds: bool, with_gts: bool, expected_matches: list[int], expected_total_gt: int
    ) -> None:
        """Regression test: the per-class loop must not force a scalar device-to-host read per class per image — that
        turns an O(1) per-image cost into O(num_classes), which dominates wall time on datasets with hundreds of classes
        (e.g. COCO's 80). The branch cases cover the three exits of the loop, each of which used to sync: the matcher
        path, the ``n_pred == 0`` path (which synced a third time on the non-crowd GT count), and ``n_gt == 0``.

        Two properties are asserted, both exact rather than bounds and both at two class counts, so
        that neither a per-class sync nor a fraction of one can creep back in:

        1. every scalar read out of a tensor (``item``/``__bool__``/``__int__``/``__float__``/
           ``__index__``) is gone, not just ``item()``;
        2. the bulk reads that remain (``tolist``) are exactly three per image — the pred labels, the
           GT labels and ``iscrowd`` — and do not grow with the class count.

        Not covered: ``_match_single_class_segm`` still moves its own scores and IoUs to host with
        ``.cpu()/.numpy()`` once per class that has detections. That is pre-existing and untouched
        here; this test fixes the cost of the classes that never reach the matcher.
        """
        # One pred and one GT per class, on a per-image diagonal grid so each parametrized case
        # drives every class down the same branch.
        boxes = [[i * 20, i * 20, i * 20 + 10, i * 20 + 10] for i in range(num_classes)]
        labels = list(range(num_classes))
        pred = self._make_pred(boxes, [0.9] * num_classes, labels) if with_preds else self._make_pred([], [], [])
        target = self._make_target(boxes, labels) if with_gts else self._make_target([], [])

        scalar_reads = ["item", "__bool__", "__int__", "__float__", "__index__"]
        counts: dict[str, int] = dict.fromkeys([*scalar_reads, "tolist"], 0)
        originals = {name: getattr(torch.Tensor, name) for name in counts}

        def make_counter(name: str) -> Callable[..., object]:
            original = originals[name]

            def counting(self: torch.Tensor, *args: object, **kwargs: object) -> object:
                counts[name] += 1
                return original(self, *args, **kwargs)

            return counting

        with ExitStack() as stack:
            for name in counts:
                stack.enter_context(patch.object(torch.Tensor, name, make_counter(name)))
            result = build_matching_data([pred], [target])

        synced = {name: counts[name] for name in scalar_reads if counts[name]}
        assert not synced, (
            f"build_matching_data triggered scalar tensor->host reads {synced} for "
            f"num_classes={num_classes}; the per-class counts come from the host-side label lists, "
            "so no branch of the loop should read a scalar out of a tensor at all"
        )
        assert counts["tolist"] == 3, (
            f"build_matching_data called Tensor.tolist() {counts['tolist']} times for "
            f"num_classes={num_classes}; it must be exactly three per image (pred labels, GT labels, "
            "iscrowd), independent of how many classes the image contains"
        )
        assert len(result) == num_classes
        for class_id in range(num_classes):
            assert result[class_id]["matches"].tolist() == expected_matches
            assert result[class_id]["total_gt"] == expected_total_gt


# ---------------------------------------------------------------------------
# Randomized differential oracle for build_matching_data(iou_type="bbox")
# ---------------------------------------------------------------------------


def _random_bbox_batch(
    rng: np.random.Generator, num_shared_preds: int, num_shared_gts: int, num_shared_classes: int, canvas: int
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build one random single-image bbox pred/target pair for the differential oracle.

    *num_shared_classes* random detections and GTs are drawn from a shared label pool, so a class
    can end up with predictions and GTs, only predictions, only GTs, or neither (if unlucky) — the
    common case ``_accumulate_bbox_class`` must handle via ``np.ix_`` slicing of the shared
    image-wide IoU matrix. On top of that pool, one extra prediction is always given a
    class id of its own (``num_shared_classes``) with no matching GT, and one extra GT is always
    given a class id of its own (``num_shared_classes + 1``) with no matching prediction — this
    guarantees the two empty-class edges (`gt_indices.size == 0`, and a GT-only class) are
    exercised on every trial rather than only probabilistically.

    Args:
        rng: Seeded NumPy random generator, local to the caller (not the global RNG state).
        num_shared_preds: Number of predictions drawn from the shared class pool.
        num_shared_gts: Number of ground truths drawn from the shared class pool.
        num_shared_classes: Size of the shared class-id pool.
        canvas: Boxes are drawn with coordinates inside a ``canvas``-square area.

    Returns:
        A ``(pred, target)`` pair shaped like one ``build_matching_data()`` batch element, with a
        random ``iscrowd`` flag on every GT.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> pred, target = _random_bbox_batch(
        ...     rng, num_shared_preds=3, num_shared_gts=2, num_shared_classes=2, canvas=16
        ... )
        >>> pred["boxes"].shape, pred["scores"].shape, pred["labels"].shape
        (torch.Size([4, 4]), torch.Size([4]), torch.Size([4]))
        >>> target["boxes"].shape, target["labels"].shape, target["iscrowd"].shape
        (torch.Size([3, 4]), torch.Size([3]), torch.Size([3]))
    """

    def _random_boxes(count: int) -> np.ndarray:
        top_left = rng.uniform(0, canvas / 2, size=(count, 2))
        extent = rng.uniform(1, canvas / 2, size=(count, 2))
        return np.concatenate([top_left, top_left + extent], axis=1)

    pred_only_class = num_shared_classes
    gt_only_class = num_shared_classes + 1

    pred_boxes = np.concatenate([_random_boxes(num_shared_preds), _random_boxes(1)], axis=0)
    pred_labels = np.append(rng.integers(0, num_shared_classes, size=num_shared_preds), pred_only_class)
    pred_scores = rng.uniform(0.01, 1.0, size=num_shared_preds + 1)

    gt_boxes = np.concatenate([_random_boxes(num_shared_gts), _random_boxes(1)], axis=0)
    gt_labels = np.append(rng.integers(0, num_shared_classes, size=num_shared_gts), gt_only_class)
    gt_crowd = rng.integers(0, 2, size=num_shared_gts + 1)

    pred = {
        "boxes": torch.tensor(pred_boxes, dtype=torch.float32),
        "scores": torch.tensor(pred_scores, dtype=torch.float32),
        "labels": torch.tensor(pred_labels, dtype=torch.int64),
    }
    target = {
        "boxes": torch.tensor(gt_boxes, dtype=torch.float32),
        "labels": torch.tensor(gt_labels, dtype=torch.int64),
        "iscrowd": torch.tensor(gt_crowd, dtype=torch.int64),
    }
    return pred, target


def _reference_bbox_matching(
    pred: dict[str, torch.Tensor], target: dict[str, torch.Tensor], iou_threshold: float
) -> dict[int, tuple[np.ndarray, np.ndarray, int]]:
    """Independently compute build_matching_data's bbox-path output, per class, as an oracle.

    Mirrors the sharing strategy ``_accumulate_bbox_class`` uses (one image-wide ``box_iou``
    matrix, sliced per class) so that a per-class slicing bug — e.g. a wrong ``np.ix_`` index —
    disagrees with this independent per-class computation instead of silently agreeing with
    itself. The actual greedy matching for each class is delegated to
    ``_reference_greedy_match``, which reimplements the matching contract from spec rather than
    reusing any of ``rfdetr.evaluation.matching``.

    Args:
        pred: One image's predictions with ``boxes``, ``scores``, ``labels``.
        target: One image's ground truths with ``boxes``, ``labels``, and optional ``iscrowd``.
        iou_threshold: Minimum IoU to count as a positive match.

    Returns:
        Dict mapping ``class_id`` to ``(matches, ignore, total_gt)``, with ``matches``/``ignore``
        in the same per-class, descending-score order ``build_matching_data()`` returns.

    Examples:
        >>> pred = {
        ...     "boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
        ...     "scores": torch.tensor([0.9]),
        ...     "labels": torch.tensor([0]),
        ... }
        >>> target = {"boxes": torch.tensor([[0.0, 0.0, 10.0, 10.0]]), "labels": torch.tensor([0])}
        >>> reference = _reference_bbox_matching(pred, target, iou_threshold=0.5)
        >>> reference[0][0].tolist(), reference[0][2]
        ([1], 1)
    """
    pred_labels_np = pred["labels"].numpy()
    gt_labels_np = target["labels"].numpy()
    scores_np = pred["scores"].numpy()
    gt_crowd = target.get("iscrowd", torch.zeros(len(gt_labels_np), dtype=torch.int64)).bool()
    iou_matrix = _reference_overlap(pred["boxes"], target["boxes"], gt_crowd)

    reference: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    for class_id in sorted(set(pred_labels_np.tolist()) | set(gt_labels_np.tolist())):
        pred_idx = np.flatnonzero(pred_labels_np == class_id)
        gt_idx = np.flatnonzero(gt_labels_np == class_id)

        if pred_idx.size == 0:
            reference[class_id] = (
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.bool_),
                int((~gt_crowd[gt_idx]).sum()),
            )
            continue
        if gt_idx.size == 0:
            reference[class_id] = (
                np.zeros(pred_idx.size, dtype=np.int64),
                np.zeros(pred_idx.size, dtype=np.bool_),
                0,
            )
            continue

        order = np.argsort(-scores_np[pred_idx], kind="stable")
        sub_iou = iou_matrix[np.ix_(pred_idx[order], gt_idx)]
        matches, ignore, total_gt = _reference_greedy_match(
            list(range(len(order))), sub_iou, gt_crowd[gt_idx], iou_threshold
        )
        reference[class_id] = (matches, ignore, total_gt)
    return reference


def _assert_matching_equals_reference(
    result: dict[int, dict[str, np.ndarray | int]], reference: dict[int, tuple[np.ndarray, np.ndarray, int]]
) -> None:
    """Assert build_matching_data's per-class output equals a (matches, ignore, total_gt) reference.

    Both ``build_matching_data()`` and ``_reference_bbox_matching()`` key on ``class_id`` and keep
    detections in per-image descending-score order, so comparing arrays directly is valid without
    re-sorting either side.

    Args:
        result: Output of ``build_matching_data()``.
        reference: ``class_id -> (matches, ignore, total_gt)`` from ``_reference_bbox_matching()``.

    Examples:
        >>> result = {0: {"matches": np.array([1]), "ignore": np.array([False]), "total_gt": 1}}
        >>> reference = {0: (np.array([1]), np.array([False]), 1)}
        >>> _assert_matching_equals_reference(result, reference)
    """
    assert set(result) == set(reference)
    for class_id, (ref_matches, ref_ignore, ref_total_gt) in reference.items():
        np.testing.assert_array_equal(result[class_id]["matches"], ref_matches)
        np.testing.assert_array_equal(result[class_id]["ignore"], ref_ignore)
        assert result[class_id]["total_gt"] == ref_total_gt


class TestBuildMatchingDataBboxDifferential:
    """Randomized differential-oracle coverage for build_matching_data(iou_type="bbox").

    ``test_greedy_loop_does_not_sync_a_tensor_per_detection`` (see ``TestMatchSingleClassSegm``) is
    this suite's only other randomized differential oracle, and it exercises the segm path only.
    The bbox path shares one image-wide ``box_iou`` matrix across classes and slices it per class
    via ``np.ix_`` (``_accumulate_bbox_class``); every other bbox-path test in
    ``TestBuildMatchingData`` hand-writes 2-3 detections, none of them drives this class-slicing
    with more than one populated class at a time.
    """

    @pytest.mark.parametrize("seed", list(range(50)))
    def test_matches_independent_reference(self, seed: int) -> None:
        """build_matching_data(iou_type="bbox") agrees with an independent per-class oracle.

        Each of the 50 independently-seeded trials builds one random single-image batch with several shared classes (so
        the ``np.ix_`` per-class slice of the one image-wide ``box_iou`` matrix is exercised for more than one class per
        trial), a random ``iscrowd`` flag on every GT, one prediction-only class, and one GT-only class (see
        ``_random_bbox_batch``). Many small, cheap trials are used instead of one large trial: each trial covers only a
        handful of classes/detections, so the seed sweep covers far more of the class/crowd/empty combinations across 50
        trials than a single larger draw would, for a comparable total detection count.
        """
        rng = np.random.default_rng(seed)
        pred, target = _random_bbox_batch(rng, num_shared_preds=8, num_shared_gts=8, num_shared_classes=4, canvas=32)

        result = build_matching_data([pred], [target], iou_type="bbox")

        reference = _reference_bbox_matching(pred, target, iou_threshold=0.5)
        _assert_matching_equals_reference(result, reference)

    @pytest.mark.parametrize("crowd_flag_scale", [pytest.param(1, id="with-crowd"), pytest.param(0, id="crowd-free")])
    @pytest.mark.parametrize("seed", list(range(10)))
    def test_single_class_image_matches_independent_reference(self, seed: int, crowd_flag_scale: int) -> None:
        """An image whose detections and GTs are all one class agrees with the same independent oracle.

        ``_random_bbox_batch`` always adds a prediction-only class and a GT-only class, so the trials above never
        produce a single-class image. Relabelling every detection and GT to one class does, and that image takes the
        path which skips per-class selection altogether — the one class owns every row and column of the image-wide
        ``box_iou`` matrix, so there is nothing to select and only the row order changes. Scaling ``iscrowd`` to zero
        pairs that with the crowd-free matching loop, which together are what a single-class evaluation actually runs.
        """
        rng = np.random.default_rng(seed)
        pred, target = _random_bbox_batch(rng, num_shared_preds=8, num_shared_gts=6, num_shared_classes=3, canvas=32)
        pred["labels"] = torch.zeros_like(pred["labels"])
        target["labels"] = torch.zeros_like(target["labels"])
        target["iscrowd"] = target["iscrowd"] * crowd_flag_scale

        result = build_matching_data([pred], [target], iou_type="bbox")

        reference = _reference_bbox_matching(pred, target, iou_threshold=0.5)
        _assert_matching_equals_reference(result, reference)


# ---------------------------------------------------------------------------
# Helper shared by TestMergeMatchingData and TestDistributedMergeMatchingData
# (used by multiple classes, so module-level rather than a staticmethod)
# ---------------------------------------------------------------------------


def _make_matching_entry(scores: list, matches: list, ignore: list, total_gt: int) -> dict:
    """Return a compact matching dict as produced by ``build_matching_data()``.

    Examples:
        >>> entry = _make_matching_entry([0.9, 0.5], [1, -1], [False, False], 2)
        >>> entry["total_gt"]
        2
        >>> [round(float(x), 3) for x in entry["scores"]]
        [0.9, 0.5]
    """
    return {
        "scores": np.array(scores, dtype=np.float32),
        "matches": np.array(matches, dtype=np.int64),
        "ignore": np.array(ignore, dtype=bool),
        "total_gt": total_gt,
    }


class TestInitMatchingAccumulator:
    """init_matching_accumulator() returns a correct empty accumulator."""

    def test_returns_empty_dict(self) -> None:
        """Returns an empty dict."""
        assert init_matching_accumulator() == {}

    def test_returned_dict_is_mutable_via_merge(self) -> None:
        """The returned dict can be populated by merge_matching_data."""
        acc = init_matching_accumulator()
        merge_matching_data(acc, {0: _make_matching_entry([0.9], [1], [False], 1)})
        assert 0 in acc


class TestMergeMatchingData:
    """merge_matching_data() correctly accumulates per-class matching dicts."""

    def test_empty_accumulator_copies_new_data(self) -> None:
        """First merge populates the accumulator with the batch data."""
        data = _make_matching_entry([0.9, 0.8], [1, 0], [False, False], 1)
        acc = merge_matching_data({}, {0: data})
        np.testing.assert_allclose(acc[0]["scores"], [0.9, 0.8], rtol=1e-6)
        np.testing.assert_array_equal(acc[0]["matches"], [1, 0])
        assert acc[0]["total_gt"] == 1

    def test_second_merge_concatenates_arrays_and_sums_total_gt(self) -> None:
        """Merging a second batch appends scores/matches/ignore and sums total_gt."""
        acc: dict = {}
        merge_matching_data(acc, {0: _make_matching_entry([0.9], [1], [False], 2)})
        merge_matching_data(acc, {0: _make_matching_entry([0.7], [0], [False], 3)})
        np.testing.assert_allclose(acc[0]["scores"], [0.9, 0.7], rtol=1e-6)
        np.testing.assert_array_equal(acc[0]["matches"], [1, 0])
        assert acc[0]["total_gt"] == 5

    def test_new_class_added_independently(self) -> None:
        """A class not yet in the accumulator is added without touching others."""
        acc = {0: _make_matching_entry([0.9], [1], [False], 1)}
        merge_matching_data(acc, {1: _make_matching_entry([0.5], [0], [False], 2)})
        assert acc[0]["total_gt"] == 1
        assert acc[1]["total_gt"] == 2

    def test_returns_same_accumulator_object(self) -> None:
        """merge_matching_data returns the same dict it was given (in-place)."""
        acc: dict = {}
        result = merge_matching_data(acc, {})
        assert result is acc

    def test_no_op_when_new_data_is_empty(self) -> None:
        """Merging an empty batch leaves the accumulator unchanged."""
        acc = {0: _make_matching_entry([0.9], [1], [False], 1)}
        merge_matching_data(acc, {})
        assert len(acc) == 1
        assert acc[0]["total_gt"] == 1

    def test_copied_arrays_are_independent_of_source(self) -> None:
        """Mutating the source entry after the first merge must not corrupt acc."""
        data = _make_matching_entry([0.9], [1], [False], 1)
        acc: dict = {}
        merge_matching_data(acc, {0: data})
        data["scores"][0] = 0.0
        assert acc[0]["scores"][0] == pytest.approx(0.9)

    def test_multiple_classes_in_single_batch_all_added(self) -> None:
        """All classes present in a single batch are merged into the accumulator."""
        batch = {
            0: _make_matching_entry([0.9], [1], [False], 1),
            1: _make_matching_entry([0.8], [0], [False], 2),
        }
        acc = merge_matching_data({}, batch)
        assert set(acc.keys()) == {0, 1}
        assert acc[0]["total_gt"] == 1
        assert acc[1]["total_gt"] == 2


class TestDistributedMergeMatchingData:
    """distributed_merge_matching_data() gathers and merges across DDP ranks."""

    def test_single_rank_returns_same_content(self) -> None:
        """In single-process mode (world_size=1), data passes through unchanged."""
        local_data = {0: _make_matching_entry([0.9], [1], [False], 1)}
        result = distributed_merge_matching_data(local_data)
        np.testing.assert_allclose(result[0]["scores"], [0.9], rtol=1e-6)
        assert result[0]["total_gt"] == 1

    def test_two_ranks_disjoint_classes(self, mocker) -> None:
        """Two ranks with disjoint classes -> merged result contains both."""
        rank0 = {0: _make_matching_entry([0.9], [1], [False], 1)}
        rank1 = {1: _make_matching_entry([0.7], [0], [False], 2)}
        mocker.patch("rfdetr.evaluation.matching.all_gather", return_value=[rank0, rank1])
        result = distributed_merge_matching_data(rank0)
        assert set(result.keys()) == {0, 1}
        assert result[0]["total_gt"] == 1
        assert result[1]["total_gt"] == 2

    def test_two_ranks_overlapping_class_concatenates(self, mocker) -> None:
        """Two ranks sharing class 0 -> arrays concatenated, total_gt summed."""
        rank0 = {0: _make_matching_entry([0.9], [1], [False], 2)}
        rank1 = {0: _make_matching_entry([0.7, 0.5], [0, 1], [False, False], 3)}
        mocker.patch("rfdetr.evaluation.matching.all_gather", return_value=[rank0, rank1])
        result = distributed_merge_matching_data(rank0)
        np.testing.assert_allclose(result[0]["scores"], [0.9, 0.7, 0.5], rtol=1e-6)
        assert result[0]["total_gt"] == 5

    def test_returns_new_dict_not_input(self) -> None:
        """Result is a new dict, not a reference to the local input."""
        local_data = {0: _make_matching_entry([0.9], [1], [False], 1)}
        result = distributed_merge_matching_data(local_data)
        assert result is not local_data
