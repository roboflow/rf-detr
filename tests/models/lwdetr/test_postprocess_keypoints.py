# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Unit tests for keypoint decoding in PostProcess."""

import pytest
import torch

from rfdetr.models.postprocess import PostProcess

_DTYPES = [
    pytest.param(torch.float16, id="float16"),
    pytest.param(torch.bfloat16, id="bfloat16"),
    pytest.param(torch.float32, id="float32"),
    pytest.param(torch.float64, id="float64"),
]


def _count_scalar_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Patch ``Tensor.__bool__`` to count scalar reads and return a one-item list holding the running count.

    Args:
        monkeypatch: Patches ``Tensor.__bool__`` for the duration of the test.

    Examples:
        >>> with pytest.MonkeyPatch.context() as patch:
        ...     reads = _count_scalar_reads(patch)
        ...     _ = bool(torch.tensor(True))
        >>> reads
        [1]
    """
    reads = [0]
    original_bool = torch.Tensor.__bool__

    def counting_bool(tensor: torch.Tensor) -> bool:
        reads[0] += 1
        return original_bool(tensor)

    monkeypatch.setattr(torch.Tensor, "__bool__", counting_bool)
    return reads


def _single_detection_outputs(
    logits: list[float], num_slots: int, channels: dict[tuple[int, int], float]
) -> dict[str, torch.Tensor]:
    """Return PostProcess outputs for one query, with zero keypoints except the given ``(slot, channel)`` values.

    Args:
        logits: Per-class logits of the single query.
        num_slots: Number of flat keypoint slots (``num_classes * max_num_keypoints``).
        channels: Values to write into the 8-channel keypoint tensor, keyed by ``(slot, channel)``.

    Examples:
        >>> outputs = _single_detection_outputs([0.0], 1, {(0, 2): 10.0})
        >>> outputs["pred_keypoints"][0, 0, 0, 2].item(), outputs["pred_logits"].shape
        (10.0, torch.Size([1, 1, 1]))
    """
    keypoints = torch.zeros((1, 1, num_slots, 8), dtype=torch.float32)
    for (slot, channel), value in channels.items():
        keypoints[0, 0, slot, channel] = value
    return {
        "pred_logits": torch.tensor([[logits]], dtype=torch.float32),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.5]]], dtype=torch.float32),
        "pred_keypoints": keypoints,
    }


class TestKeypointTracePrecision:
    """Trace fusion must retain finite predictions across inference dtypes."""

    @pytest.mark.parametrize("dtype", _DTYPES)
    def test_multiple_detections_preserve_score_dtype(self, dtype: torch.dtype) -> None:
        """Vector trace fusion preserves score dtype and finite identity-covariance scores."""
        postprocess = PostProcess(num_select=2, num_keypoints_per_class=[2])
        keypoints = torch.zeros(1, 2, 2, 8, dtype=dtype)
        keypoints[..., 2] = -20.0
        outputs = {
            "pred_logits": torch.full((1, 2, 1), 4.0, dtype=dtype),
            "pred_boxes": torch.full((1, 2, 4), 0.5, dtype=dtype),
            "pred_keypoints": keypoints,
        }
        original_keypoints = keypoints.clone()

        result = postprocess(outputs, torch.tensor([[48, 64]]))[0]

        object_probability = torch.tensor(4.0, dtype=torch.float64).sigmoid()
        fused_probability = object_probability * 2.0**-postprocess.trace_alpha
        expected = (fused_probability / (1.0 + fused_probability)).expand(2)
        assert result["scores"].dtype == dtype
        torch.testing.assert_close(result["scores"].double(), expected, rtol=0.005, atol=1e-6)
        torch.testing.assert_close(keypoints, original_keypoints, rtol=0, atol=0)

    @pytest.mark.parametrize("dtype", _DTYPES)
    @pytest.mark.parametrize("findable_logit", [-100.0, -20.0, -8.0, 0.0, 8.0])
    def test_log_mean_trace_matches_covariance(self, dtype: torch.dtype, findable_logit: float) -> None:
        """Compare batched log traces with an independently inverted precision matrix."""
        active_keypoints = torch.zeros(2, 3, 8, dtype=dtype)
        active_keypoints[..., 2] = torch.tensor([findable_logit, findable_logit + 1, findable_logit - 1], dtype=dtype)
        active_keypoints[1, :, 4:7] = torch.tensor(
            [[0.125, 0.375, -0.5], [-0.25, -0.5, 0.25], [0.5, 0.0, -0.125]], dtype=dtype
        )
        reference = active_keypoints.double()
        cholesky = torch.zeros(2, 3, 2, 2, dtype=torch.float64)
        cholesky[..., 0, 0] = reference[..., 4].exp()
        cholesky[..., 1, 0] = reference[..., 5]
        cholesky[..., 1, 1] = reference[..., 6].exp()
        inverse = torch.linalg.inv(cholesky)
        covariance = inverse.transpose(-1, -2) @ inverse
        traces = covariance.diagonal(dim1=-2, dim2=-1).sum(-1)
        weights = reference[..., 2].sigmoid().clamp(min=1e-12)
        expected = ((traces * weights).sum(-1) / weights.sum(-1)).log()

        actual = PostProcess._keypoint_log_mean_trace(active_keypoints)

        torch.testing.assert_close(actual.double(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("schema", [[17], [0, 17], [0, 3, 0, 5]])
def test_keypoint_schema_never_reads_a_scalar_from_the_device(
    monkeypatch: pytest.MonkeyPatch, schema: list[int]
) -> None:
    """No keypoint schema makes decoding or trace fusion turn a tensor into a Python bool, which synchronizes CUDA."""
    num_classes = len(schema)
    max_keypoints = max(schema)
    postprocess = PostProcess(num_select=num_classes, num_keypoints_per_class=schema)
    outputs = {
        "pred_logits": torch.arange(num_classes, dtype=torch.float32).view(1, 1, num_classes),
        "pred_boxes": torch.full((1, 1, 4), 0.5),
        "pred_keypoints": torch.randn(1, 1, num_classes * max_keypoints, 8),
    }
    target_sizes = torch.tensor([[100, 200]])
    scalar_reads = _count_scalar_reads(monkeypatch)

    results = postprocess(outputs, target_sizes)

    assert scalar_reads[0] == 0
    assert results[0]["keypoints"].shape == (num_classes, max_keypoints, 3)


def test_static_keypoint_schema_skips_absent_active_class_without_stale_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """An active keypoint class fully absent from an image's detections must still decode to zeros.

    The parametrized test above always builds ``pred_logits`` with ``arange``, which picks the single active class every
    time. This drives the real checkpoint schema ``[0, 17]`` with every detection classified as the zero-keypoint
    background class, so no row may take the values decoded for the active class (1).
    """
    postprocess = PostProcess(num_select=2, num_keypoints_per_class=[0, 17])
    outputs = {
        "pred_logits": torch.tensor([[[10.0, -10.0], [10.0, -10.0]]], dtype=torch.float32),
        "pred_boxes": torch.full((1, 2, 4), 0.5),
        "pred_keypoints": torch.randn(1, 2, 34, 8),
    }
    target_sizes = torch.tensor([[100, 200]])
    scalar_reads = _count_scalar_reads(monkeypatch)

    results = postprocess(outputs, target_sizes)

    assert scalar_reads[0] == 0
    keypoints = results[0]["keypoints"]
    assert keypoints.shape == (2, 17, 3)
    assert torch.equal(keypoints, torch.zeros_like(keypoints))


def _decode_row(
    row: torch.Tensor, label: int, score: torch.Tensor, counts: list[int], trace_alpha: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode one detection on its own, on a 10 by 20 image: the reference for decoding all rows at once.

    Args:
        row: The query's raw keypoints, ``(len(counts) * max(counts), 8)``.
        label: The detection's class id.
        score: The detection's score before fusion.
        counts: Number of keypoints of each class.
        trace_alpha: Weight of the localization uncertainty in the score.

    Returns:
        The score, the keypoints and the precision of the detection.

    Examples:
        >>> score, keypoints, _ = _decode_row(torch.ones(1, 8), 1, torch.tensor(0.5), [1], 0.2)
        >>> score.item(), keypoints.tolist()
        (0.5, [[0.0, 0.0, 0.0]])
    """
    slots = max(counts)
    keypoints, precision = row.new_zeros(slots, 3), row.new_full((slots, 3), float("nan"))
    if label >= len(counts):
        return score, keypoints, precision
    active = row[label * slots :][: counts[label]]
    keypoints[: counts[label]] = torch.stack([active[:, 0] * 20, active[:, 1] * 10, active[:, 2].sigmoid()], dim=1)
    precision[: counts[label]] = active[:, 4:7]
    if trace_alpha > 0:
        log_trace = PostProcess._keypoint_log_mean_trace(active).to(row.dtype) if counts[label] else row.new_zeros(())
        score = torch.sigmoid(torch.log(score) - trace_alpha * log_trace)
    return score, keypoints, precision


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("trace_alpha", [0.0, 0.2])
def test_mixed_classes_decode_as_each_row_alone(trace_alpha: float, dtype: torch.dtype) -> None:
    """Rows of two keypoint classes, a class without keypoints and a class outside the schema keep their own values."""
    counts = [2, 0, 3]
    generator = torch.Generator().manual_seed(0)
    outputs = {
        "pred_logits": torch.randn((1, 6, 4), generator=generator).to(dtype),
        "pred_boxes": torch.full((1, 6, 4), 0.5, dtype=dtype),
        "pred_keypoints": torch.randn((1, 6, 9, 8), generator=generator).to(dtype),
    }
    target_sizes = torch.tensor([[10, 20]])

    result = PostProcess(24, num_keypoints_per_class=counts, trace_alpha=trace_alpha)(outputs, target_sizes)[0]

    plain_scores = PostProcess(24)({key: outputs[key] for key in ("pred_logits", "pred_boxes")}, target_sizes)[0]
    assert result["labels"].unique().tolist() == [0, 1, 2, 3]
    for index, (label, query) in enumerate(zip(result["labels"].tolist(), result["query_indices"].tolist())):
        score, keypoints, precision = _decode_row(
            outputs["pred_keypoints"][0, query], label, plain_scores["scores"][index], counts, trace_alpha
        )
        torch.testing.assert_close(result["scores"][index], score, rtol=0, atol=1e-7)
        torch.testing.assert_close(result["keypoints"][index], keypoints, rtol=0, atol=1e-5)
        torch.testing.assert_close(result["keypoint_precision_cholesky"][index], precision, equal_nan=True)


@pytest.mark.parametrize("num_keypoints_per_class", [[17], [0, 17], [2, 0, 3]])
def test_decoding_never_waits_for_the_device(num_keypoints_per_class: list[int]) -> None:
    """Keypoints decode on the meta device, where reading a value or sizing a boolean index raises.

    On CUDA each such read makes the host wait for the engine, so this pins that decoding only queues work.
    """
    num_slots = len(num_keypoints_per_class) * max(num_keypoints_per_class)
    outputs = {
        "pred_logits": torch.zeros((2, 6, 4), device="meta"),
        "pred_boxes": torch.zeros((2, 6, 4), device="meta"),
        "pred_keypoints": torch.zeros((2, 6, num_slots, 8), device="meta"),
    }
    postprocess = PostProcess(num_select=5, num_keypoints_per_class=num_keypoints_per_class, trace_alpha=0.2)

    results = postprocess(outputs, torch.zeros((2, 2), device="meta"))

    assert [result["keypoints"].shape for result in results] == [(5, max(num_keypoints_per_class), 3)] * 2


def test_emits_keypoints_and_precision_for_top_detections() -> None:
    """PostProcess should emit keypoints and raw precision parameters for top detections."""
    postprocess = PostProcess(num_select=2, num_keypoints_per_class=[17])
    outputs = {
        "pred_logits": torch.tensor([[[10.0, -10.0], [9.0, -10.0]]], dtype=torch.float32),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.5], [0.4, 0.6, 0.2, 0.3]]], dtype=torch.float32),
        "pred_keypoints": torch.zeros((1, 2, 17, 8), dtype=torch.float32),
    }
    outputs["pred_keypoints"][0, :, :, 0] = 0.5
    outputs["pred_keypoints"][0, :, :, 1] = 0.25
    outputs["pred_keypoints"][0, :, :, 2] = 3.0
    outputs["pred_keypoints"][0, :, :, 4] = 0.25
    outputs["pred_keypoints"][0, :, :, 5] = 0.5
    outputs["pred_keypoints"][0, :, :, 6] = -0.25

    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)
    results = postprocess(outputs, target_sizes)
    keypoints = results[0]["keypoints"]
    keypoint_precision = results[0]["keypoint_precision_cholesky"]

    assert keypoints.shape == (2, 17, 3)
    assert torch.allclose(keypoints[:, :, 0], torch.full((2, 17), 100.0))
    assert torch.allclose(keypoints[:, :, 1], torch.full((2, 17), 25.0))
    assert torch.all((keypoints[:, :, 2] > 0) & (keypoints[:, :, 2] < 1))
    assert keypoint_precision.shape == (2, 17, 3)
    torch.testing.assert_close(keypoint_precision[:, :, 0], torch.full((2, 17), 0.25))
    torch.testing.assert_close(keypoint_precision[:, :, 1], torch.full((2, 17), 0.5))
    torch.testing.assert_close(keypoint_precision[:, :, 2], torch.full((2, 17), -0.25))


def test_gather_keypoints_for_queries_repeats_duplicated_indices() -> None:
    """Duplicated and out-of-order query indices must each reproduce that query's exact keypoint rows.

    Top-k selection can pick the same query under two classes, so the gather has to copy the full per-query keypoint
    block verbatim for every occurrence.
    """
    out_keypoints_i = torch.randn(4, 17, 8)
    query_indices = torch.tensor([3, 1, 3])  # query 3 selected twice, out of order

    gathered = PostProcess._gather_keypoints_for_queries(out_keypoints_i, query_indices)

    assert gathered.shape == (3, 17, 8)
    assert torch.equal(gathered[0], out_keypoints_i[3])
    assert torch.equal(gathered[1], out_keypoints_i[1])
    assert torch.equal(gathered[2], out_keypoints_i[3])


def test_decodes_duplicated_and_out_of_order_queries() -> None:
    """Duplicated and out-of-order query selection must decode each occurrence from the correct source query.

    Drives dupe/out-of-order ``topk_boxes`` through the full class-filtering path (``_decode_keypoints_for_image``)
    rather than the raw gather helper: two detections that select the same query under the same class must produce
    identical decoded keypoints, while an interleaved detection must decode a different query's block.
    """
    postprocess = PostProcess(num_keypoints_per_class=[2, 2])
    out_keypoints = torch.randn(1, 4, 4, 8)  # (B, Q, num_classes * max_kpts, D); D >= 7 for precision cols
    topk_boxes = torch.tensor([[2, 1, 2]])  # query 2 selected twice, query 1 interleaved (out of order)
    labels = torch.zeros(1, 3, dtype=torch.long)  # all class 0 so the two query-2 picks decode identically
    scores = torch.rand(1, 3)
    boxes = torch.zeros(1, 3, 4)
    target_sizes = torch.tensor([[100, 200]])  # (h, w)

    results = postprocess._postprocess_keypoints(out_keypoints, scores, labels, boxes, topk_boxes, target_sizes)
    keypoints = results[0]["keypoints"]  # (3, max_num_keypoints=2, 3)

    assert keypoints.shape == (3, 2, 3)
    assert torch.equal(keypoints[0], keypoints[2])  # same query + class → identical decoded keypoints
    # Independent decode of query 1's class-0 block (flat slots 0,1) confirms out-of-order gather picks the right query.
    img_h, img_w = 100, 200
    q1_class0 = out_keypoints[0, 1, 0:2]
    expected1 = torch.stack([q1_class0[:, 0] * img_w, q1_class0[:, 1] * img_h, q1_class0[:, 2].sigmoid()], dim=-1)
    torch.testing.assert_close(keypoints[1], expected1)


def test_selects_class_specific_keypoint_slots() -> None:
    """Class-specific keypoint slots should be selected from padded per-class keypoint tensors."""
    postprocess = PostProcess(num_select=1, num_keypoints_per_class=[2, 1])
    # class 0 slots: [0, 1], class 1 slots: [2, 3]
    outputs = _single_detection_outputs([0.0, 10.0], 4, {(2, 0): 0.25, (2, 1): 0.4, (2, 2): 2.0})

    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)
    results = postprocess(outputs, target_sizes)
    keypoints = results[0]["keypoints"]
    keypoint_precision = results[0]["keypoint_precision_cholesky"]

    assert keypoints.shape == (1, 2, 3)
    assert torch.allclose(keypoints[0, 0, 0], torch.tensor(50.0))
    assert torch.allclose(keypoints[0, 0, 1], torch.tensor(40.0))
    assert 0.0 < keypoints[0, 0, 2].item() < 1.0
    torch.testing.assert_close(keypoints[0, 1], torch.zeros(3))
    torch.testing.assert_close(keypoint_precision[0, 1], torch.full((3,), float("nan")), equal_nan=True)


def test_trace_alpha_rescores_active_keypoints_only() -> None:
    """Trace fusion should use active keypoints for the predicted class and ignore padded slots."""
    postprocess = PostProcess(num_select=1, num_keypoints_per_class=[2, 1], trace_alpha=1.0)
    # class 1 has one active slot at flat index 2 and one padded inactive slot at flat index 3.
    outputs = _single_detection_outputs(
        [-10.0, 0.0], 4, {(2, 2): 10.0, (2, 4): 0.0, (2, 5): 0.0, (2, 6): 0.0, (3, 2): 10.0, (3, 4): -2.0, (3, 6): -2.0}
    )

    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)
    results = postprocess(outputs, target_sizes)

    expected_score = torch.tensor([0.2], dtype=torch.float32)
    torch.testing.assert_close(results[0]["scores"], expected_score, rtol=1e-4, atol=1e-6)


def test_trace_alpha_normalizes_large_fused_scores() -> None:
    """Trace-fused keypoint scores should be bounded after empirical normalization."""
    postprocess = PostProcess(num_select=1, num_keypoints_per_class=[1], trace_alpha=1.0)
    outputs = _single_detection_outputs([10.0], 1, {(0, 2): 10.0, (0, 4): 2.0, (0, 5): 0.0, (0, 6): 2.0})

    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)
    results = postprocess(outputs, target_sizes)

    original_score = torch.sigmoid(torch.tensor([10.0], dtype=torch.float32))
    mean_trace = torch.tensor([2.0], dtype=torch.float32) * torch.exp(torch.tensor([-4.0], dtype=torch.float32))
    fused_score = original_score * mean_trace.pow(-1.0)
    expected_score = fused_score / (1.0 + fused_score)
    assert fused_score.item() > 1.0
    assert 0.0 < results[0]["scores"].item() < 1.0
    torch.testing.assert_close(results[0]["scores"], expected_score, rtol=1e-4, atol=1e-6)


def test_trace_alpha_clamps_overflowing_fused_scores() -> None:
    """Trace fusion should stay finite and strictly below 1.0 when the raw fused score overflows."""
    postprocess = PostProcess(num_select=1, num_keypoints_per_class=[1], trace_alpha=1.0)
    outputs = _single_detection_outputs([0.0], 1, {(0, 2): 10.0, (0, 4): 50.0, (0, 5): 0.0, (0, 6): 50.0})

    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)
    results = postprocess(outputs, target_sizes)

    score = results[0]["scores"]
    expected_score = torch.nextafter(torch.ones_like(score), torch.zeros_like(score))
    assert torch.isfinite(score).all()
    assert 0.0 < score.item() < 1.0
    torch.testing.assert_close(score, expected_score, rtol=0.0, atol=0.0)


def test_trace_alpha_uses_log_space_for_extreme_trace() -> None:
    """Trace fusion should stay finite for extreme covariance terms."""
    postprocess = PostProcess(num_select=1, num_keypoints_per_class=[1])
    outputs = _single_detection_outputs([0.0], 1, {(0, 2): 10.0, (0, 4): -50.0, (0, 5): 0.0, (0, 6): 0.0})

    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)
    results = postprocess(outputs, target_sizes)

    expected_score = torch.tensor([0.5], dtype=torch.float32) * torch.exp(torch.tensor([-20.0], dtype=torch.float32))
    torch.testing.assert_close(results[0]["scores"], expected_score, rtol=1e-4, atol=1e-12)


def test_rejects_masks_and_keypoints_together() -> None:
    """PostProcess should raise ValueError when both pred_masks and pred_keypoints are present."""
    postprocess = PostProcess(num_select=10)
    outputs = {
        "pred_logits": torch.zeros((1, 2, 2)),
        "pred_boxes": torch.zeros((1, 2, 4)),
        "pred_masks": torch.zeros((1, 2, 4, 4)),
        "pred_keypoints": torch.zeros((1, 2, 17, 8)),
    }
    target_sizes = torch.tensor([[100, 200]], dtype=torch.int64)

    with pytest.raises(ValueError) as exc_info:
        postprocess(outputs, target_sizes)

    assert "cannot be used together" in str(exc_info.value)
