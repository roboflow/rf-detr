# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Device-resident target staging, matching and IA-BCE for single-GPU training graphs."""

from __future__ import annotations

from typing import Any, NamedTuple

import torch
from torch import Tensor

from rfdetr.models.criterion import SetCriterion, _batched_detection_loss_tensors
from rfdetr.models.matcher import HungarianMatcher, _check_captured_assignment_offsets
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy, generalized_box_iou, pairwise_box_l1_cost


class PackedTargets(NamedTuple):
    """Store padded boxes and labels plus the number of real rows in each image."""

    boxes: Tensor
    labels: Tensor
    counts: Tensor


def pack_targets(targets: list[dict[str, Tensor]], capacity: int) -> PackedTargets:
    """Pack a ragged batch for copying into stable CUDA graph buffers.

    Args:
        targets: Per-image detection annotations on one device.
        capacity: Reserved target rows per image, including at least one for an empty batch.

    Returns:
        Padded tensors on the input device and the exact per-image lengths.

    Raises:
        ValueError: If ``targets`` is empty, ``capacity`` is below 1, an image has more targets than ``capacity``, or
            its boxes are not one row of four coordinates per label.
        TypeError: If an image's labels are not int32 or int64 class indices.

    Examples:
        >>> target = {"boxes": torch.zeros(0, 4), "labels": torch.empty(0, dtype=torch.long)}
        >>> packed = pack_targets([target], 2)
        >>> packed.counts.tolist(), packed.boxes.shape
        ([0], torch.Size([1, 2, 4]))
    """
    if not targets or capacity < 1:
        raise ValueError("Expected at least one image and a positive target capacity.")
    sizes = [len(t["labels"]) for t in targets]
    if max(sizes) > capacity:
        raise ValueError(f"Target capacity {capacity} is below the largest image count {max(sizes)}.")
    box_dtype = targets[0]["boxes"].dtype
    for index, (target, size) in enumerate(zip(targets, sizes, strict=True)):
        if target["labels"].dtype not in (torch.int32, torch.int64):
            raise TypeError("Detection labels must be integer class indices.")
        # Check here because the copy below would broadcast a single coordinate or a single box.
        if target["boxes"].shape != (size, 4):
            raise ValueError(
                f"Target {index} has boxes of shape {tuple(target['boxes'].shape)} for {size} labels. "
                f"Expected ({size}, 4)."
            )
        box_dtype = torch.promote_types(box_dtype, target["boxes"].dtype)
    boxes = targets[0]["boxes"].new_zeros((len(targets), capacity, 4), dtype=box_dtype)
    labels = targets[0]["labels"].new_zeros((len(targets), capacity), dtype=torch.int64)
    for i, (target, size) in enumerate(zip(targets, sizes, strict=True)):
        boxes[i, :size].copy_(target["boxes"])
        labels[i, :size].copy_(target["labels"])
    return PackedTargets(boxes, labels, labels.new_tensor(sizes))


@torch.no_grad()
def _assign(logits: Tensor, boxes: Tensor, targets: PackedTargets, groups: int, matcher: HungarianMatcher) -> Tensor:
    """Solve a rectangular assignment for each image and each proposal group on the device."""
    # Triton is an optional Linux/CUDA backend. Import only inside the eligible training path.
    from rfdetr.models._captured_assignment_triton import batched_assignment, replace_nonfinite_costs

    batch, queries, classes = logits.shape
    focal_cost = matcher._focal_classification_cost(logits)
    # The reference indexes the class dimension with ordinary PyTorch indices (including negative labels).
    labels = torch.where(targets.labels < 0, targets.labels + classes, targets.labels)
    class_cost = focal_cost.gather(2, labels[:, None].expand(batch, queries, -1))
    corners = box_cxcywh_to_xyxy(boxes)
    target_corners = box_cxcywh_to_xyxy(targets.boxes)
    l1 = pairwise_box_l1_cost(boxes, targets.boxes)
    giou = torch.vmap(generalized_box_iou)(corners, target_corners)
    costs = matcher.cost_bbox * l1 + matcher.cost_class * class_cost + matcher.cost_giou * -giou
    costs = replace_nonfinite_costs(
        costs if costs.dtype == torch.float64 else costs.float(),
        boxes,
        corners,
        targets.boxes,
        target_corners,
        labels,
        targets.counts,
        focal_cost,
        (matcher.cost_class, matcher.cost_bbox, matcher.cost_giou),
    )
    return batched_assignment(costs.reshape(batch * groups, queries // groups, -1), targets.counts, groups).reshape(
        batch, queries
    )


def _supervised_layers(outputs: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """List final, auxiliary and encoder detections with their loss suffixes."""
    layers = [(outputs, "")]
    layers.extend((layer, f"_{index}") for index, layer in enumerate(outputs.get("aux_outputs", ())))
    if "enc_outputs" in outputs:
        layers.append((outputs["enc_outputs"], "_enc"))
    return layers


class PackedDetectionLoss:
    """Evaluate all independently supervised detection exits without transferring indices to the host."""

    def __init__(self, criterion: SetCriterion) -> None:
        """Read the matcher, focal exponent, group count and denominator settings from the live criterion.

        Args:
            criterion: Detection criterion whose matcher and loss settings the packed loss reproduces.

        Raises:
            ValueError: If the matcher is not the built-in Hungarian matcher, IA-BCE is off, or the losses are not
                exactly labels, boxes and cardinality.
        """
        if (
            type(criterion.matcher) is not HungarianMatcher
            or not criterion.ia_bce_loss
            or set(criterion.losses) != {"labels", "boxes", "cardinality"}
        ):
            raise ValueError("Full-step CUDA graphs require the built-in detection matcher and IA-BCE losses.")
        self.matcher = criterion.matcher
        self.groups = criterion.group_detr
        self.sum_groups = criterion.sum_group_losses
        self.alpha = criterion.focal_alpha

    def _check_assignment_offsets(self, outputs: dict[str, Any], targets: PackedTargets) -> None:
        """Check each supervised assignment's indexing range using host shape metadata.

        Args:
            outputs: Detector outputs for every supervised exit.
            targets: Padded targets of the batch.

        Raises:
            ValueError: If an exit would make a matching kernel form a memory offset above ``2**31 - 1``.
        """
        capacity = targets.labels.shape[1]
        offset_limit = torch.iinfo(torch.int32).max
        for layer, _ in _supervised_layers(outputs):
            batch, queries, classes = layer["pred_logits"].shape
            _check_captured_assignment_offsets(batch * self.groups, queries // self.groups, capacity)
            # The scan that replaces non-finite costs indexes every query's class costs with 32-bit integers.
            largest_offset = batch * queries * classes - 1
            if largest_offset > offset_limit:
                raise ValueError(
                    f"Captured class costs would form memory offset {largest_offset}, above the kernel's 32-bit limit "
                    f"{offset_limit}, for {batch} images of {queries} queries and {classes} classes. "
                    "Use a smaller batch, or train with full_step_cuda_graph=False."
                )

    def __call__(self, outputs: dict[str, Any], targets: PackedTargets) -> dict[str, Tensor]:
        """Return the eager criterion's loss and diagnostic keys for final, auxiliary and encoder outputs."""
        denominator = (targets.counts.sum() * (1 if self.sum_groups else self.groups)).float().clamp_min(1)
        result = {}
        for layer, suffix in _supervised_layers(outputs):
            logits, boxes = layer["pred_logits"], layer["pred_boxes"]
            assigned = _assign(logits, boxes, targets, self.groups, self.matcher)
            batch, queries = assigned.shape
            matched = assigned >= 0
            indices = assigned.clamp_min(0)
            labels = targets.labels.gather(1, indices)
            target_boxes = targets.boxes.gather(1, indices[..., None].expand(-1, -1, 4))
            # Each query has one slot, even when unmatched. This keeps gather/scatter indices unique:
            # an inactive padded slot cannot overwrite the positive logit or gradient of a real match.
            batch_indices = torch.arange(batch, device=boxes.device)[:, None].expand(-1, queries).reshape(1, -1)
            query_indices = torch.arange(queries, device=boxes.device).repeat(batch)[None]
            # Eager box losses never read unmatched coordinates. Mask before computing
            # IoU so an unmatched non-finite prediction cannot poison the reduction.
            loss_boxes = torch.where(matched[..., None], boxes, 0.0)
            target_boxes = torch.where(matched[..., None], target_boxes, 0.0)
            ce, bbox, giou, cardinality = _batched_detection_loss_tensors(
                logits[None],
                loss_boxes[None],
                batch_indices,
                query_indices,
                labels.reshape(1, -1),
                target_boxes.reshape(1, -1, 4),
                matched.reshape(1, -1).float(),
                targets.counts,
                denominator,
                self.alpha,
                unpadded_targets=True,
            )
            result.update(
                {
                    key + suffix: value[0]
                    for key, value in (
                        ("loss_ce", ce),
                        ("loss_bbox", bbox),
                        ("loss_giou", giou),
                        ("cardinality_error", cardinality),
                    )
                }
            )
            if not suffix:
                predicted = logits.detach().topk(1, dim=-1).indices.squeeze(-1)
                result["class_error"] = 100 - 100 * (
                    (predicted == labels) & matched
                ).sum().float() / matched.sum().clamp_min(1)
        return result
