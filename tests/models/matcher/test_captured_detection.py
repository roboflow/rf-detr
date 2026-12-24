# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Compare the static CUDA-graph representation of matching and IA-BCE with the eager detection criterion."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
import torch
from pytest_mock import MockerFixture
from scipy.optimize import linear_sum_assignment

from rfdetr.models import _captured_detection as captured
from rfdetr.models.criterion import SetCriterion
from rfdetr.models.matcher import HungarianMatcher, _check_captured_assignment_offsets
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from tests._markers import _cuda_marks, _requires_linux, _requires_native_cuda_bf16, _requires_triton
from tests.models.matcher.helpers import _random_detection_batch

#: Select real GPU execution for tests using the Linux Triton assignment kernels.
_linux_cuda = [*_cuda_marks, _requires_linux, _requires_triton]


def test_pack_targets_preserves_empty_images() -> None:
    """A replay can change target counts without using padded targets as annotations."""
    _, targets = _random_detection_batch(seed=7, sizes=[0, 3, 1])
    packed = captured.pack_targets(targets, capacity=4)
    assert packed.counts.tolist() == [0, 3, 1]
    for row, target in enumerate(targets):
        length = target["labels"].numel()
        torch.testing.assert_close(packed.boxes[row, :length], target["boxes"])
        torch.testing.assert_close(packed.labels[row, :length], target["labels"])
        assert not packed.boxes[row, length:].any()


def test_pack_targets_promotes_mixed_box_dtypes() -> None:
    """Packing mixed box dtypes follows torch's promotion rule across images."""
    _, targets = _random_detection_batch(seed=7, sizes=[1, 2])
    targets[0]["boxes"] = targets[0]["boxes"].half()
    assert captured.pack_targets(targets, capacity=4).boxes.dtype == torch.float32


def test_pack_targets_rejects_nonintegral_labels() -> None:
    """Packing rejects floating-point class indices."""
    _, targets = _random_detection_batch(seed=7, sizes=[1])
    with pytest.raises(TypeError, match="class indices"):
        captured.pack_targets([{**targets[0], "labels": targets[0]["labels"].float()}], capacity=4)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((3, 1), id="one-coordinate-per-box"),
        pytest.param((1, 4), id="one-box-for-three-labels"),
        pytest.param((4,), id="flat-box"),
    ],
)
def test_pack_targets_rejects_broadcastable_boxes(shape: tuple[int, ...]) -> None:
    """Boxes that are not one row of four coordinates per label raise instead of being repeated to fit."""
    target = {"boxes": torch.full(shape, 0.5), "labels": torch.tensor([0, 1, 2])}
    with pytest.raises(ValueError, match="Target 0 has boxes of shape"):
        captured.pack_targets([target], capacity=4)


def test_pack_targets_rejects_insufficient_capacity() -> None:
    """A full target buffer must grow before packing an oversized image."""
    _, targets = _random_detection_batch(seed=7, sizes=[3])
    with pytest.raises(ValueError, match="capacity"):
        captured.pack_targets(targets, capacity=2)


@pytest.mark.parametrize(
    ("device", "logit_dtype"),
    [
        ("cpu", torch.float32),
        ("cpu", torch.float16),
        ("cpu", torch.bfloat16),
        pytest.param("cuda", torch.float32, marks=_linux_cuda),
        pytest.param("cuda", torch.float16, marks=_linux_cuda),
        pytest.param("cuda", torch.bfloat16, marks=[*_linux_cuda, _requires_native_cuda_bf16], id="cuda-bf16"),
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


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=_linux_cuda)])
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


class TestCapturedAssignmentOffsets:
    """The captured assignment must refuse a batch whose kernel offsets do not fit 32-bit integers."""

    @pytest.mark.parametrize(
        ("problems", "queries", "capacity", "block"),
        [
            pytest.param(2048, 1024, 1024, 1024, id="cost-offset"),
            pytest.param(4096, 1024, 512, 1024, id="capacity-limits-search-row"),
            pytest.param(2**29, 3, 1, 4, id="buffer-offset"),
        ],
    )
    def test_accepts_largest_offset_at_int32_max(self, problems: int, queries: int, capacity: int, block: int) -> None:
        """A batch whose largest offset is exactly 2**31 - 1 passes, whether costs or the potentials reach it."""
        assert _check_captured_assignment_offsets(problems, queries, capacity) == block

    @pytest.mark.parametrize(
        ("problems", "queries", "capacity"),
        [
            pytest.param(2049, 1024, 1024, id="cost-offset"),
            pytest.param(4096, 512, 1024, id="masked-transposed-lane"),
            pytest.param(2**29 + 1, 3, 1, id="buffer-offset"),
        ],
    )
    def test_rejects_offset_past_int32_max(self, problems: int, queries: int, capacity: int) -> None:
        """Reject overflow in a cost, a masked lane or a scratch buffer and explain how to disable capture."""
        with pytest.raises(ValueError, match="32-bit.*full_step_cuda_graph=False"):
            _check_captured_assignment_offsets(problems, queries, capacity)

    @pytest.mark.parametrize(
        ("classes", "accepted"),
        [pytest.param(8192, True, id="last-offset-at-int32-max"), pytest.param(8193, False, id="one-class-more")],
    )
    @pytest.mark.parametrize("exit_name", ["final", "auxiliary", "encoder"])
    def test_class_cost_offsets_fit_int32(self, classes: int, accepted: bool, exit_name: str) -> None:
        """The non-finite cost scan indexes queries by classes in 32 bits, so a larger class table is refused."""
        criterion = SetCriterion(
            num_classes=classes,
            matcher=HungarianMatcher(),
            weight_dict={},
            focal_alpha=0.25,
            losses=["labels", "boxes", "cardinality"],
            ia_bce_loss=True,
        )
        ordinary = {"pred_logits": torch.empty((64, 4096, 3), device="meta")}
        checked = {"pred_logits": torch.empty((64, 4096, classes), device="meta")}
        exits = {"final": checked, "auxiliary": {"aux_outputs": [checked]}, "encoder": {"enc_outputs": checked}}
        targets = captured.PackedTargets(
            torch.empty((64, 128, 4), device="meta"),
            torch.empty((64, 128), dtype=torch.long, device="meta"),
            torch.empty(64, dtype=torch.long, device="meta"),
        )
        expected = nullcontext() if accepted else pytest.raises(ValueError, match="32-bit.*full_step_cuda_graph=False")

        with expected:
            captured.PackedDetectionLoss(criterion)._check_assignment_offsets({**ordinary, **exits[exit_name]}, targets)

    @pytest.mark.gpu
    @_requires_triton
    def test_batched_assignment_refuses_oversized_batch(self, mocker: MockerFixture) -> None:
        """The dispatch rejects unsafe shapes before allocating, materializing costs or launching."""
        from rfdetr.models import _captured_assignment_triton as backend

        costs = mocker.Mock(spec=torch.Tensor, shape=torch.Size((2049, 1024, 1024)), device=torch.device("meta"))
        costs.contiguous.side_effect = AssertionError("Unsupported costs reached materialization")
        counts = torch.empty(2049, dtype=torch.int64, device="meta")
        device_operations = mocker.patch.object(backend, "torch")
        device_operations.zeros.side_effect = AssertionError("Unsupported shape reached scratch allocation")
        kernel = mocker.patch.object(backend, "_assignment_kernel")
        kernel.__getitem__.side_effect = AssertionError("Unsupported shape reached the assignment kernel")

        with pytest.raises(ValueError, match="32-bit"):
            backend.batched_assignment(costs, counts, groups=1)

        costs.contiguous.assert_not_called()
        assert not device_operations.mock_calls
        assert not kernel.mock_calls


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=_linux_cuda)])
def test_nonfinite_replacement_uses_cross_image_extrema(device: str) -> None:
    """An invalid local cost must receive the global sentinel, including finite costs from other images."""
    from rfdetr.models._captured_assignment_triton import replace_nonfinite_costs

    boxes = torch.zeros(2, 2, 4, device=device)
    boxes[1, :, 0] = 10
    boxes[0, 0, 0] = float("nan")
    target_boxes = torch.zeros(2, 2, 4, device=device)
    target_boxes[0, 0, 0] = -20
    # The first image has one real target. Its unused slot lies far enough out to raise the sentinel if it were read.
    target_boxes[0, 1, 0] = -1000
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
