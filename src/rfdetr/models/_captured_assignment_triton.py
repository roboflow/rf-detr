# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Shape-static, batched rectangular assignment with real per-image target lengths.

Adapted from Ivan Karpukhin and Borda's Apache-2.0 torch-linear-assignment Triton implementation (revision
73fc5a48b1e518169da7bbdd16266d0b7ba40016). Each program solves only its real columns. Target counts remain device
tensors so the same CUDA graph can replay differently populated batches.
"""

# Triton's JIT DSL is intentionally untyped.
# mypy: disable-error-code="import-not-found, import-untyped, untyped-decorator, no-untyped-def"

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor

from rfdetr.models.matcher import _check_captured_assignment_offsets


@triton.jit
def _assignment_kernel(
    cost,
    counts,
    assignments,
    row_potentials,
    column_potentials,
    column_for_row,
    row_for_column,
    infeasible,
    num_queries: tl.constexpr,
    target_capacity: tl.constexpr,
    num_groups: tl.constexpr,
    block_size: tl.constexpr,
):
    """Solve one image and group using rectangular shortest augmenting paths."""
    batch_index = tl.program_id(0)
    lane = tl.arange(0, block_size)
    targets = tl.load(counts + batch_index // num_groups).to(tl.int32)
    transposed = targets < num_queries
    num_rows = tl.minimum(targets, num_queries)
    num_columns = tl.maximum(targets, num_queries)
    column_mask = lane < num_columns
    row_mask = lane < num_rows

    cost = cost + batch_index * num_queries * target_capacity
    row_potentials = row_potentials + batch_index * block_size
    column_potentials = column_potentials + batch_index * block_size
    column_for_row = column_for_row + batch_index * block_size
    row_for_column = row_for_column + batch_index * block_size

    for current_row in tl.range(0, num_rows, num_stages=1):
        scanned_rows = tl.zeros((block_size,), tl.int1)
        scanned_columns = tl.zeros((block_size,), tl.int1)
        active_columns = column_mask
        scan_positions = num_columns - lane - 1
        path = tl.full((block_size,), -1, tl.int32)
        shortest_path_costs = tl.full((block_size,), float("inf"), tl.float64)
        scanned_row_costs = tl.zeros((block_size,), tl.float64)

        sink = -1
        current_potential = tl.load(row_potentials + current_row)
        # Keep all solver arithmetic in double, as in SciPy's rectangular solver.
        min_value = current_potential - current_potential
        search_row = current_row
        num_remaining = num_columns

        # Wide matrices usually reach an unmatched sink early; do not execute
        # the remaining masked column-search iterations after that point.
        searching = True
        while searching:
            scanned_rows = scanned_rows | (row_mask & (lane == search_row) & searching)
            candidate_mask = active_columns & searching
            previous_cost = shortest_path_costs
            reduced_cost = (
                min_value
                - tl.load(row_potentials + search_row)
                + tl.load(
                    cost
                    + tl.where(transposed, lane * target_capacity + search_row, search_row * target_capacity + lane),
                    mask=candidate_mask,
                    other=float("inf"),
                )
                - tl.load(column_potentials + lane, mask=candidate_mask, other=0.0)
            )
            improved = candidate_mask & (reduced_cost < previous_cost)
            candidate_cost = tl.where(improved, reduced_cost, previous_cost)
            shortest_path_costs = candidate_cost
            path = tl.where(improved, search_row, path)

            # The legacy solver scans a swap-removed ``remaining`` array. Track
            # each column's current scan position locally to preserve its exact
            # last-unmatched/first-matched tie rule without shared scratch writes.
            lowest = tl.min(
                tl.where(candidate_mask, candidate_cost, float("inf")),
                axis=0,
            )
            has_candidate = lowest != float("inf")
            step_valid = searching & has_candidate
            tied = candidate_mask & (candidate_cost == lowest)
            matched_rows = tl.load(row_for_column + lane, mask=candidate_mask, other=0)
            last_unmatched_position = tl.max(
                tl.where(tied & (matched_rows == -1), scan_positions, -1),
                axis=0,
            )
            first_tied_position = tl.min(
                tl.where(tied, scan_positions, num_columns),
                axis=0,
            )
            selected_position = tl.where(
                last_unmatched_position >= 0,
                last_unmatched_position,
                first_tied_position,
            )
            selected_column = tl.max(
                tl.where(candidate_mask & (scan_positions == selected_position), lane, -1),
                axis=0,
            )
            selected_column = tl.where(step_valid, selected_column, 0)
            selected_row = tl.load(row_for_column + selected_column)

            # A matched row enters the search tree through ``selected_column``.
            # Save that column's shortest cost by row now, avoiding a dynamic
            # gather from the loop-carried column vector after the search.
            matched_step = step_valid & (selected_row != -1)
            scanned_row_costs = tl.where(
                row_mask & (lane == selected_row) & matched_step,
                lowest,
                scanned_row_costs,
            )
            sink = tl.where(step_valid & (selected_row == -1), selected_column, sink)
            search_row = tl.where(
                matched_step,
                selected_row,
                search_row,
            )
            scanned_columns = scanned_columns | (column_mask & (lane == selected_column) & step_valid)
            last_index = num_remaining - 1
            last_column = tl.max(
                tl.where(active_columns & (scan_positions == last_index), lane, -1),
                axis=0,
            )
            scan_positions = tl.where(
                active_columns & (lane == last_column) & step_valid,
                selected_position,
                scan_positions,
            )
            active_columns = active_columns & ~((lane == selected_column) & step_valid)
            num_remaining = tl.where(step_valid, num_remaining - 1, num_remaining)
            min_value = tl.where(step_valid, lowest, min_value)
            tl.store(infeasible + batch_index, 1, mask=searching & ~has_candidate)
            searching = matched_step

        solved = sink != -1
        tl.store(infeasible + batch_index, 1, mask=~solved)

        tl.store(row_potentials + current_row, current_potential + min_value, mask=solved)
        visited_rows = scanned_rows
        update_row = solved & row_mask & visited_rows & (lane != current_row)
        tl.store(
            row_potentials + lane,
            tl.load(row_potentials + lane, mask=row_mask, other=0.0) + min_value - scanned_row_costs,
            mask=update_row,
        )

        update_column = solved & column_mask & scanned_columns
        tl.store(
            column_potentials + lane,
            tl.load(column_potentials + lane, mask=column_mask, other=0.0) - min_value + shortest_path_costs,
            mask=update_column,
        )

        augmenting = solved
        augmenting_column = sink
        augmentation_steps = 0
        # Recover only the actual path while retaining the row-count safety cap.
        while augmenting & (augmentation_steps < num_rows):
            safe_column = tl.where(augmenting, augmenting_column, 0)
            augmenting_row = tl.max(
                tl.where(column_mask & (lane == safe_column), path, -1),
                axis=0,
            )
            safe_row = tl.where(augmenting, augmenting_row, 0)
            previous_column = tl.load(column_for_row + safe_row)
            tl.store(row_for_column + safe_column, augmenting_row, mask=augmenting)
            tl.store(column_for_row + safe_row, augmenting_column, mask=augmenting)
            augmenting = augmenting & (augmenting_row != current_row)
            augmenting_column = tl.where(augmenting, previous_column, augmenting_column)
            augmentation_steps += 1

        # The next row consumes the assignments and potentials written above.
        tl.debug_barrier()

    selected = tl.where(transposed, row_for_column, column_for_row)
    matched = tl.load(selected + lane, mask=lane < num_queries, other=-1)
    tl.store(assignments + batch_index * num_queries + lane, matched, mask=lane < num_queries)


def batched_assignment(costs: Tensor, counts: Tensor, groups: int) -> Tensor:
    """Return one target index per query, with -1 marking an unmatched query.

    Args:
        costs: Contiguous CUDA costs, shaped (batch * groups, queries per group, capacity).
        counts: Number of real target columns for each image.
        groups: Number of independently matched groups per image.

    Returns:
        Dense int64 assignments on the cost device.

    Raises:
        ValueError: If the batch would make the kernel form a memory offset above ``2**31 - 1``.
    """
    batch_groups, queries, capacity = costs.shape
    block = triton.next_power_of_2(max(queries, capacity))
    # Shapes only: nothing is read from the device, so the check is safe during CUDA graph capture.
    _check_captured_assignment_offsets(batch_groups, queries, capacity, block)
    row_potentials = torch.zeros((batch_groups, block), dtype=torch.float64, device=costs.device)
    column_potentials = torch.zeros_like(row_potentials)
    column_for_row = torch.full((batch_groups, block), -1, dtype=torch.int32, device=costs.device)
    row_for_column = torch.full_like(column_for_row, -1)
    infeasible = torch.zeros(batch_groups, dtype=torch.int32, device=costs.device)
    assignments = torch.empty((batch_groups, queries), dtype=torch.int64, device=costs.device)
    _assignment_kernel[(batch_groups,)](
        costs.contiguous(),
        counts,
        assignments,
        row_potentials,
        column_potentials,
        column_for_row,
        row_for_column,
        infeasible,
        num_queries=queries,
        target_capacity=capacity,
        num_groups=groups,
        block_size=block,
        num_warps=1,
        enable_fp_fusion=False,
    )
    torch._assert_async(~infeasible.any(), "Hungarian assignment is infeasible")
    return assignments


@triton.jit
def _global_extrema(
    invalid,
    boxes,
    corners,
    target_boxes,
    target_corners,
    labels,
    counts,
    focal_cost,
    extrema,
    total_queries: tl.constexpr,
    num_target_slots: tl.constexpr,
    target_capacity: tl.constexpr,
    num_classes: tl.constexpr,
    class_weight: tl.constexpr,
    box_weight: tl.constexpr,
    giou_weight: tl.constexpr,
    row_block_size: tl.constexpr,
    column_block_size: tl.constexpr,
):
    """Stream cross-image extrema on the rare batch that needs the native nonfinite cost sentinel."""
    block = tl.program_id(0)
    maximum = tl.full((), -float("inf"), extrema.dtype.element_ty)
    magnitude = tl.full((), 0.0, extrema.dtype.element_ty)
    if tl.load(invalid):
        rows = block * row_block_size + tl.arange(0, row_block_size)
        row_mask = rows < total_queries
        center_x = tl.load(boxes + rows * 4, row_mask, 0)[:, None]
        center_y = tl.load(boxes + rows * 4 + 1, row_mask, 0)[:, None]
        width = tl.load(boxes + rows * 4 + 2, row_mask, 0)[:, None]
        height = tl.load(boxes + rows * 4 + 3, row_mask, 0)[:, None]
        left = tl.load(corners + rows * 4, row_mask, 0)[:, None]
        top = tl.load(corners + rows * 4 + 1, row_mask, 0)[:, None]
        right = tl.load(corners + rows * 4 + 2, row_mask, 0)[:, None]
        bottom = tl.load(corners + rows * 4 + 3, row_mask, 0)[:, None]
        for start in range(tl.cdiv(num_target_slots, column_block_size)):
            columns = start * column_block_size + tl.arange(0, column_block_size)
            count = tl.load(counts + columns // target_capacity, columns < num_target_slots, 0)
            mask = (columns < num_target_slots) & (columns % target_capacity < count)
            target_center_x = tl.load(target_boxes + columns * 4, mask, 0)[None, :]
            target_center_y = tl.load(target_boxes + columns * 4 + 1, mask, 0)[None, :]
            target_width = tl.load(target_boxes + columns * 4 + 2, mask, 0)[None, :]
            target_height = tl.load(target_boxes + columns * 4 + 3, mask, 0)[None, :]
            target_left = tl.load(target_corners + columns * 4, mask, 0)[None, :]
            target_top = tl.load(target_corners + columns * 4 + 1, mask, 0)[None, :]
            target_right = tl.load(target_corners + columns * 4 + 2, mask, 0)[None, :]
            target_bottom = tl.load(target_corners + columns * 4 + 3, mask, 0)[None, :]
            label = tl.load(labels + columns, mask, 0)
            valid = row_mask[:, None] & mask[None, :]
            class_cost = tl.load(focal_cost + rows[:, None] * num_classes + label[None, :], valid, 0)
            box_l1_cost = (
                (tl.abs(center_x - target_center_x) + tl.abs(center_y - target_center_y)) + tl.abs(width - target_width)
            ) + tl.abs(height - target_height)
            # Match torch.maximum/minimum's NaN propagation and FP32 division.
            intersection_width = tl.maximum(
                tl.minimum(right, target_right, propagate_nan=tl.PropagateNan.ALL)
                - tl.maximum(left, target_left, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            intersection_height = tl.maximum(
                tl.minimum(bottom, target_bottom, propagate_nan=tl.PropagateNan.ALL)
                - tl.maximum(top, target_top, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            intersection = intersection_width * intersection_height
            union = (
                (right - left) * (bottom - top)
                + (target_right - target_left) * (target_bottom - target_top)
                - intersection
            )
            enclosing_width = tl.maximum(
                tl.maximum(right, target_right, propagate_nan=tl.PropagateNan.ALL)
                - tl.minimum(left, target_left, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            enclosing_height = tl.maximum(
                tl.maximum(bottom, target_bottom, propagate_nan=tl.PropagateNan.ALL)
                - tl.minimum(top, target_top, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            area = enclosing_width * enclosing_height
            giou = tl.div_rn(intersection, tl.maximum(union, 1.0e-7)) - tl.div_rn(
                area - union, tl.maximum(area, 1.0e-7)
            )
            cost = box_weight * box_l1_cost + class_weight * class_cost + giou_weight * (-giou)
            finite = valid & (tl.abs(cost) < float("inf"))
            maximum = tl.maximum(maximum, tl.max(tl.max(tl.where(finite, cost, -float("inf")), 1), 0))
            magnitude = tl.maximum(magnitude, tl.max(tl.max(tl.where(finite, tl.abs(cost), 0), 1), 0))
    tl.store(extrema + block * 2, maximum)
    tl.store(extrema + block * 2 + 1, magnitude)


def replace_nonfinite_costs(
    costs: Tensor,
    boxes: Tensor,
    corners: Tensor,
    target_boxes: Tensor,
    target_corners: Tensor,
    labels: Tensor,
    counts: Tensor,
    focal_cost: Tensor,
    weights: tuple[float, float, float],
) -> Tensor:
    """Replace invalid costs with the eager matcher's sentinel computed across all real queries and targets.

    Args:
        costs: Within-image costs of shape (batch, queries, target capacity).
        boxes: Predicted center, width and height per query.
        corners: Predicted boxes in xyxy format.
        target_boxes: Padded target boxes in center, width and height format.
        target_corners: Padded target boxes in xyxy format.
        labels: Padded class indices.
        counts: Number of real targets per image.
        focal_cost: Per-query and per-class focal cost.
        weights: Classification, L1 and generalized-IoU cost coefficients.

    Returns:
        The fixed-size cost tensor with nonfinite values replaced.
    """
    real = torch.arange(labels.shape[1], device=costs.device)[None] < counts[:, None]
    finite = torch.isfinite(costs)
    invalid = (~finite & real[:, None]).any()
    rows = boxes.shape[0] * boxes.shape[1]
    blocks = triton.cdiv(rows, 32)
    extrema = costs.new_empty((blocks, 2))
    _global_extrema[(blocks,)](
        invalid,
        boxes.contiguous(),
        corners.contiguous(),
        target_boxes,
        target_corners.contiguous(),
        labels,
        counts,
        focal_cost.contiguous(),
        extrema,
        total_queries=rows,
        num_target_slots=labels.numel(),
        target_capacity=labels.shape[1],
        num_classes=focal_cost.shape[-1],
        class_weight=weights[0],
        box_weight=weights[1],
        giou_weight=weights[2],
        row_block_size=32,
        column_block_size=32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    replacement = extrema[:, 0].amax() + extrema[:, 1].amax() + 1.0
    replacement = torch.where(torch.isfinite(replacement), replacement, torch.finfo(costs.dtype).max)
    return torch.where(finite, costs, replacement)
