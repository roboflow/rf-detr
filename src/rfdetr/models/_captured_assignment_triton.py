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


@triton.jit
def _assignment_kernel(
    cost,
    counts,
    assignments,
    u,
    v,
    col4row,
    row4col,
    infeasible,
    QUERIES: tl.constexpr,  # noqa: N803
    CAPACITY: tl.constexpr,  # noqa: N803
    GROUPS: tl.constexpr,  # noqa: N803
    BLOCK_N: tl.constexpr,  # noqa: N803
):
    """Solve one image and group using rectangular shortest augmenting paths."""
    batch_index = tl.program_id(0)
    lane = tl.arange(0, BLOCK_N)
    targets = tl.load(counts + batch_index // GROUPS).to(tl.int32)
    queries = QUERIES
    transposed = targets < queries
    num_rows = tl.minimum(targets, queries)
    num_columns = tl.maximum(targets, queries)
    column_mask = lane < num_columns
    row_mask = lane < num_rows

    cost = cost + batch_index * QUERIES * CAPACITY
    u = u + batch_index * BLOCK_N
    v = v + batch_index * BLOCK_N
    col4row = col4row + batch_index * BLOCK_N
    row4col = row4col + batch_index * BLOCK_N

    for current_row in tl.range(0, num_rows, num_stages=1):
        scanned_rows = tl.zeros((BLOCK_N,), tl.int1)
        scanned_columns = tl.zeros((BLOCK_N,), tl.int1)
        active_columns = column_mask
        scan_positions = num_columns - lane - 1
        path = tl.full((BLOCK_N,), -1, tl.int32)
        shortest_path_costs = tl.full((BLOCK_N,), float("inf"), tl.float64)
        scanned_row_costs = tl.zeros((BLOCK_N,), tl.float64)

        sink = -1
        current_potential = tl.load(u + current_row)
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
                - tl.load(u + search_row)
                + tl.load(
                    cost + tl.where(transposed, lane * CAPACITY + search_row, search_row * CAPACITY + lane),
                    mask=candidate_mask,
                    other=float("inf"),
                )
                - tl.load(v + lane, mask=candidate_mask, other=0.0)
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
            matched_rows = tl.load(row4col + lane, mask=candidate_mask, other=0)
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
            selected_row = tl.load(row4col + selected_column)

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

        tl.store(u + current_row, current_potential + min_value, mask=solved)
        visited_rows = scanned_rows
        update_row = solved & row_mask & visited_rows & (lane != current_row)
        tl.store(
            u + lane,
            tl.load(u + lane, mask=row_mask, other=0.0) + min_value - scanned_row_costs,
            mask=update_row,
        )

        update_column = solved & column_mask & scanned_columns
        tl.store(
            v + lane,
            tl.load(v + lane, mask=column_mask, other=0.0) - min_value + shortest_path_costs,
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
            previous_column = tl.load(col4row + safe_row)
            tl.store(row4col + safe_column, augmenting_row, mask=augmenting)
            tl.store(col4row + safe_row, augmenting_column, mask=augmenting)
            augmenting = augmenting & (augmenting_row != current_row)
            augmenting_column = tl.where(augmenting, previous_column, augmenting_column)
            augmentation_steps += 1

        # The next row consumes the assignments and potentials written above.
        tl.debug_barrier()

    selected = tl.where(transposed, row4col, col4row)
    matched = tl.load(selected + lane, mask=lane < queries, other=-1)
    tl.store(assignments + batch_index * QUERIES + lane, matched, mask=lane < QUERIES)


def batched_assignment(costs: Tensor, counts: Tensor, groups: int) -> Tensor:
    """Return one target index per query, with -1 marking an unmatched query.

    Args:
        costs: Contiguous CUDA costs, shaped (batch * groups, queries per group, capacity).
        counts: Number of real target columns for each image.
        groups: Number of independently matched groups per image.

    Returns:
        Dense int64 assignments on the cost device.
    """
    batch_groups, queries, capacity = costs.shape
    block = triton.next_power_of_2(max(queries, capacity))
    u = torch.zeros((batch_groups, block), dtype=torch.float64, device=costs.device)
    v = torch.zeros_like(u)
    col4row = torch.full((batch_groups, block), -1, dtype=torch.int32, device=costs.device)
    row4col = torch.full_like(col4row, -1)
    infeasible = torch.zeros(batch_groups, dtype=torch.int32, device=costs.device)
    assignments = torch.empty((batch_groups, queries), dtype=torch.int64, device=costs.device)
    _assignment_kernel[(batch_groups,)](
        costs.contiguous(),
        counts,
        assignments,
        u,
        v,
        col4row,
        row4col,
        infeasible,
        QUERIES=queries,
        CAPACITY=capacity,
        GROUPS=groups,
        BLOCK_N=block,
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
    N: tl.constexpr,  # noqa: N803
    T: tl.constexpr,  # noqa: N803
    CAPACITY: tl.constexpr,  # noqa: N803
    CLASSES: tl.constexpr,  # noqa: N803
    CLASS_WEIGHT: tl.constexpr,  # noqa: N803
    BOX_WEIGHT: tl.constexpr,  # noqa: N803
    GIOU_WEIGHT: tl.constexpr,  # noqa: N803
    R: tl.constexpr,  # noqa: N803
    C: tl.constexpr,  # noqa: N803
):
    """Stream cross-image extrema on the rare batch that needs the native nonfinite cost sentinel."""
    block = tl.program_id(0)
    maximum = tl.full((), -float("inf"), extrema.dtype.element_ty)
    magnitude = tl.full((), 0.0, extrema.dtype.element_ty)
    if tl.load(invalid):
        rows = block * R + tl.arange(0, R)
        row_mask = rows < N
        x = tl.load(boxes + rows * 4, row_mask, 0)[:, None]
        y = tl.load(boxes + rows * 4 + 1, row_mask, 0)[:, None]
        w = tl.load(boxes + rows * 4 + 2, row_mask, 0)[:, None]
        h = tl.load(boxes + rows * 4 + 3, row_mask, 0)[:, None]
        x0 = tl.load(corners + rows * 4, row_mask, 0)[:, None]
        y0 = tl.load(corners + rows * 4 + 1, row_mask, 0)[:, None]
        x1 = tl.load(corners + rows * 4 + 2, row_mask, 0)[:, None]
        y1 = tl.load(corners + rows * 4 + 3, row_mask, 0)[:, None]
        for start in range(tl.cdiv(T, C)):
            cols = start * C + tl.arange(0, C)
            count = tl.load(counts + cols // CAPACITY, cols < T, 0)
            mask = (cols < T) & (cols % CAPACITY < count)
            tx = tl.load(target_boxes + cols * 4, mask, 0)[None, :]
            ty = tl.load(target_boxes + cols * 4 + 1, mask, 0)[None, :]
            tw = tl.load(target_boxes + cols * 4 + 2, mask, 0)[None, :]
            th = tl.load(target_boxes + cols * 4 + 3, mask, 0)[None, :]
            tx0 = tl.load(target_corners + cols * 4, mask, 0)[None, :]
            ty0 = tl.load(target_corners + cols * 4 + 1, mask, 0)[None, :]
            tx1 = tl.load(target_corners + cols * 4 + 2, mask, 0)[None, :]
            ty1 = tl.load(target_corners + cols * 4 + 3, mask, 0)[None, :]
            label = tl.load(labels + cols, mask, 0)
            valid = row_mask[:, None] & mask[None, :]
            cls = tl.load(focal_cost + rows[:, None] * CLASSES + label[None, :], valid, 0)
            l1 = ((tl.abs(x - tx) + tl.abs(y - ty)) + tl.abs(w - tw)) + tl.abs(h - th)
            # Match torch.maximum/minimum's NaN propagation and FP32 division.
            iw = tl.maximum(
                tl.minimum(x1, tx1, propagate_nan=tl.PropagateNan.ALL)
                - tl.maximum(x0, tx0, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            ih = tl.maximum(
                tl.minimum(y1, ty1, propagate_nan=tl.PropagateNan.ALL)
                - tl.maximum(y0, ty0, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            inter = iw * ih
            union = (x1 - x0) * (y1 - y0) + (tx1 - tx0) * (ty1 - ty0) - inter
            cw = tl.maximum(
                tl.maximum(x1, tx1, propagate_nan=tl.PropagateNan.ALL)
                - tl.minimum(x0, tx0, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            ch = tl.maximum(
                tl.maximum(y1, ty1, propagate_nan=tl.PropagateNan.ALL)
                - tl.minimum(y0, ty0, propagate_nan=tl.PropagateNan.ALL),
                0,
                propagate_nan=tl.PropagateNan.ALL,
            )
            area = cw * ch
            giou = tl.div_rn(inter, tl.maximum(union, 1.0e-7)) - tl.div_rn(area - union, tl.maximum(area, 1.0e-7))
            cost = BOX_WEIGHT * l1 + CLASS_WEIGHT * cls + GIOU_WEIGHT * (-giou)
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
    """Apply the eager matcher's finite sentinel without building its cross-image matrix on ordinary batches."""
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
        N=rows,
        T=labels.numel(),
        CAPACITY=labels.shape[1],
        CLASSES=focal_cost.shape[-1],
        CLASS_WEIGHT=weights[0],
        BOX_WEIGHT=weights[1],
        GIOU_WEIGHT=weights[2],
        R=32,
        C=32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    replacement = extrema[:, 0].amax() + extrema[:, 1].amax() + 1.0
    replacement = torch.where(torch.isfinite(replacement), replacement, torch.finfo(costs.dtype).max)
    return torch.where(finite, costs, replacement)
