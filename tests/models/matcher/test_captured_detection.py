# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Compare the static CUDA-graph representation of matching and IA-BCE with the eager detection criterion."""

from __future__ import annotations

import pytest
import torch
from scipy.optimize import linear_sum_assignment

from rfdetr.models import _captured_detection as captured
from rfdetr.models.criterion import SetCriterion
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from tests._markers import _cuda_triton_marks, _requires_cuda_bf16
from tests.models.matcher.helpers import _random_detection_batch


class TestPackTargets:
    """Variable-length detection targets are packed into the fixed-size tensors a CUDA graph replays."""

    def test_empty_and_ragged_images_are_zero_padded(self) -> None:
        """Images with no, three and one box keep their true counts, and the unused slots stay zero."""
        _, targets = _random_detection_batch(seed=7, sizes=[0, 3, 1])
        packed = captured.pack_targets(targets, capacity=4)
        assert packed.counts.tolist() == [0, 3, 1]
        for row, target in enumerate(targets):
            length = target["labels"].numel()
            torch.testing.assert_close(packed.boxes[row, :length], target["boxes"])
            torch.testing.assert_close(packed.labels[row, :length], target["labels"])
            assert not packed.boxes[row, length:].any()

    def test_mixed_box_dtypes_promote_to_float32(self) -> None:
        """A half-precision first image must not drag the packed boxes of the whole batch down to half precision."""
        _, targets = _random_detection_batch(seed=7, sizes=[0, 3, 1])
        targets[0]["boxes"] = targets[0]["boxes"].half()
        assert captured.pack_targets(targets, capacity=4).boxes.dtype == torch.float32

    def test_float_labels_raise_type_error(self) -> None:
        """Labels given as floats are refused, because packing needs integer class indices."""
        _, targets = _random_detection_batch(seed=7, sizes=[0, 3, 1])
        with pytest.raises(TypeError, match="class indices"):
            captured.pack_targets([{**targets[2], "labels": targets[2]["labels"].float()}], capacity=4)

    def test_capacity_below_largest_image_raises(self) -> None:
        """A capacity of two cannot hold the image with three boxes, so packing refuses instead of truncating."""
        _, targets = _random_detection_batch(seed=7, sizes=[0, 3, 1])
        with pytest.raises(ValueError, match="capacity"):
            captured.pack_targets(targets, capacity=2)


@pytest.mark.parametrize(
    ("device", "logit_dtype"),
    [
        ("cpu", torch.float32),
        ("cpu", torch.float16),
        ("cpu", torch.bfloat16),
        pytest.param("cuda", torch.float32, marks=_cuda_triton_marks),
        pytest.param("cuda", torch.float16, marks=_cuda_triton_marks),
        pytest.param("cuda", torch.bfloat16, marks=[*_cuda_triton_marks, _requires_cuda_bf16]),
    ],
)
@pytest.mark.parametrize(("counts", "sum_groups"), [([0, 2, 5], False), ([2, 0, 1], True), ([0, 0, 0], False)])
def test_static_losses_and_gradients_match_eager(
    device: str, logit_dtype: torch.dtype, counts: list[int], sum_groups: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check each independently matched exit, the group denominator, gradients and empty-image handling."""
    matcher = HungarianMatcher(cost_class=2, cost_bbox=5, cost_giou=2, focal_alpha=0.25)
    criterion = SetCriterion(
        num_classes=5,
        matcher=matcher,
        weight_dict={},
        focal_alpha=0.25,
        losses=["labels", "boxes", "cardinality"],
        group_detr=2,
        sum_group_losses=sum_groups,
        ia_bce_loss=True,
    )
    _, raw = _random_detection_batch(seed=81, sizes=counts)
    targets = [{k: v.to(device) for k, v in t.items()} for t in raw]
    eager_layers = []
    static_layers = []
    for seed in (83, 89, 97):
        layer, _ = _random_detection_batch(seed=seed, sizes=counts)
        layer["pred_logits"] = layer["pred_logits"].to(logit_dtype)
        eager_layers.append({k: v.to(device).requires_grad_() for k, v in layer.items()})
        static_layers.append({k: v.to(device).detach().clone().requires_grad_() for k, v in layer.items()})

    if device == "cpu":
        # Use the native matcher to isolate the static loss on CPU. The CUDA
        # parameter exercises the Triton solver as well on identical examples.
        def assign(
            logits: torch.Tensor,
            boxes: torch.Tensor,
            packed: captured.PackedTargets,
            groups: int,
            native: HungarianMatcher,
        ) -> torch.Tensor:
            """Provide fixed-size query assignments from the CPU reference solver."""
            indices = native({"pred_logits": logits, "pred_boxes": boxes}, targets, group_detr=groups)
            dense = torch.full(logits.shape[:2], -1, dtype=torch.int64)
            for row, (src, dst) in enumerate(indices):
                dense[row, src] = dst
            return dense

        monkeypatch.setattr(captured, "_assign", assign)

    eager = criterion({**eager_layers[0], "aux_outputs": [eager_layers[1]], "enc_outputs": eager_layers[2]}, targets)
    static = captured.PackedDetectionLoss(criterion)(
        {**static_layers[0], "aux_outputs": [static_layers[1]], "enc_outputs": static_layers[2]},
        captured.pack_targets(targets, capacity=7),
    )
    assert static.keys() == eager.keys()
    for name in eager:
        torch.testing.assert_close(static[name].reshape(-1), eager[name].reshape(-1))
    for losses in (eager, static):
        sum(v for k, v in losses.items() if k.startswith("loss_")).backward()
    for expected, actual in zip(eager_layers, static_layers, strict=True):
        for key in expected:
            torch.testing.assert_close(actual[key].grad, expected[key].grad)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=_cuda_triton_marks)])
@pytest.mark.parametrize("ties", [False, True])
def test_rectangular_assignment_uses_real_columns(device: str, ties: bool) -> None:
    """Both orientations and matching groups must reproduce SciPy, including its deterministic tie breaking."""
    from rfdetr.models._captured_assignment_triton import batched_assignment

    groups, queries, capacity = 2, 3, 7
    counts = torch.tensor([0, 2, 3, 5])
    generator = torch.Generator().manual_seed(101)
    costs = torch.randn(len(counts) * groups, queries, capacity, generator=generator)
    if ties:
        costs.zero_()
    expected = torch.full(costs.shape[:2], -1, dtype=torch.int64)
    for row, cost in enumerate(costs):
        length = int(counts[row // groups])
        src, dst = linear_sum_assignment(cost[:, :length].numpy())
        expected[row, src] = torch.as_tensor(dst)
        cost[:, length:] = -1e6
    actual = batched_assignment(costs.to(device), counts.to(device), groups).cpu()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=_cuda_triton_marks)])
def test_nonfinite_replacement_uses_cross_image_extrema(device: str) -> None:
    """An invalid local cost must receive the global sentinel, including finite costs from other images."""
    from rfdetr.models._captured_assignment_triton import replace_nonfinite_costs

    boxes = torch.zeros(2, 2, 4, device=device)
    boxes[1, :, 0] = 10
    boxes[0, 0, 0] = float("nan")
    target_boxes = torch.zeros(2, 2, 4, device=device)
    target_boxes[0, :, 0] = -20
    counts = torch.tensor([1, 2], device=device)
    labels = torch.zeros(2, 2, dtype=torch.long, device=device)
    focal = torch.zeros(2, 2, 1, device=device)
    costs = (boxes[:, :, None, :] - target_boxes[:, None, :, :]).abs().sum(-1)
    global_costs = torch.cdist(boxes.flatten(0, 1), torch.cat([target_boxes[0, :1], target_boxes[1]]), p=1)
    expected = HungarianMatcher._sanitize_cost_matrix(global_costs)[0, 0]
    sanitized = replace_nonfinite_costs(
        costs,
        boxes,
        box_cxcywh_to_xyxy(boxes),
        target_boxes,
        box_cxcywh_to_xyxy(target_boxes),
        labels,
        counts,
        focal,
        (0.0, 1.0, 0.0),
    )
    torch.testing.assert_close(sanitized[0, 0, 0], expected)
    torch.testing.assert_close(sanitized[1], costs[1])
