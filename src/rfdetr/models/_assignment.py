# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Batched linear assignment solver for :class:`~rfdetr.models.matcher.HungarianMatcher`.

Wraps ``torch_linear_assignment`` behind a narrow, matcher-shaped API: fold every problem across
every decoder/aux/enc layer of one training step into a single batched call, then hand back only
the small integer index pairs. See ``.plans/active/plan-native-linear-assignment.md`` Phase M3
Item 2 for the measurement evidence and design rationale.

Two properties of the dependency drive the design, both measured on an L4 at RF-DETR shapes
(``bench_gpu_solver.py``, ``group_width=300``, targets 1-30):

* **The win scales with the batched problem count, not the problem size.** 52 problems measured
  1.15-1.37x SciPy (and 0.89-0.93x at 15-30 targets); 208 measured 2.0-2.5x; 624 measured ~5.9x.
  Splitting a step's problems across several calls therefore costs real throughput, so every
  problem in a step is padded to a common target count and solved in one call. Where the solver
  compiles a GPU kernel for each target count, that count is also rounded up to a multiple of
  eight, so nearby counts share one kernel.
* **A call costs more on the host than on the device.** At these shapes kernel launches, input
  checks and output conversion outweigh the solve itself. This module therefore takes index pairs
  straight from the solver (``batch_linear_assignment_indices``, ``torch-hungarian`` 0.2.0 and
  newer), skips the solver's input checks, which repeat the finite-cost check the matcher already
  made, and transfers both index tensors together.

This module makes no exact synchronization claim; the call structure keeps a whole step together
because the solver's throughput depends on its batch size.

Backend selection is left to the dependency, which owns that policy (its Triton CUDA kernel on
Linux NVIDIA compute capability >= 8.0 with Torch >= 2.4, SciPy on everything else) and falls back
internally. The module only repeats that rule in :func:`_solver_compiles_kernels`, because the
dependency does not expose it and rounding the width up would slow every SciPy solve. The answer
changes the padded width, never which assignments are optimal.

``torch_linear_assignment`` ships in the ``train`` extra, and it is imported inside the solve
helper rather than at module scope: ``rfdetr.models`` imports ``criterion`` -> ``matcher`` -> this
module, so a module-scope import would make a plain ``import rfdetr`` fail on an inference-only
install that has no reason to solve an assignment problem at all.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from rfdetr.utilities.package import is_installed

#: Padded target counts are rounded up to a multiple of this where the solver compiles one kernel per count.
_COMPILED_TARGET_STEP = 8


def _solve_to_indices(stacked: Tensor) -> tuple[Tensor, Tensor]:
    """Solve a uniform batch of problems and return host-side index pairs.

    Costs must be finite; the caller checks that before calling. The solver is called with
    ``validate="off"``, so on its CUDA kernel it reads no error flag back, and a NaN or infinite
    cost yields unspecified indices instead of raising. Its SciPy route, used off CUDA, on
    unsupported GPUs and for very small batches, still raises for such input.

    Args:
        stacked: ``[num_problems, group_width, targets]`` finite costs, all problems the same shape.

    Returns:
        ``(rows, cols)``, each a host ``[num_problems, min(group_width, targets)]`` int64 tensor,
        with ``rows`` ascending within each problem.

    Examples:
        >>> import torch
        >>> rows, cols = _solve_to_indices(torch.arange(4, dtype=torch.float32).reshape(1, 2, 2))
        >>> rows.tolist(), cols.tolist()
        ([[0, 1]], [[0, 1]])
    """
    # Optional-dependency boundary: see the module docstring -- importing this at module scope
    # would break `import rfdetr` for inference-only installs, which never reach this function.
    import torch_linear_assignment  # type: ignore[import-not-found,import-untyped,unused-ignore]

    rows, cols = torch_linear_assignment.batch_linear_assignment_indices(stacked, validate="off")
    # The single device-to-host transfer for the whole step.
    pair = torch.stack((rows, cols)).cpu()
    return pair[0], pair[1]


def _solver_compiles_kernels(cost: Tensor) -> bool:
    """Tell whether the solver compiles a GPU kernel for this cost instead of solving it with SciPy.

    ``torch-hungarian`` 0.2.0 to 0.4.0 does not expose its route, so this repeats its device rule:
    an NVIDIA CUDA tensor on Linux with Torch 2.4 or newer, compute capability 8.0 or newer and the
    ``triton`` package installed. It leaves out the library's shortcut that solves very small
    batches with SciPy. A host or batch where the answer is wrong only gets wider SciPy problems or
    more kernel compiles.

    Args:
        cost: Any tensor on the device the solve runs on.

    Returns:
        ``True`` where each new padded target count costs a kernel compile.

    Examples:
        >>> _solver_compiles_kernels(torch.zeros(1))
        False
    """
    if not cost.is_cuda or sys.platform != "linux" or torch.version.cuda is None:
        return False
    # `torch.__version__` compares as a version, not as text, so 2.10 counts as newer than 2.4.
    return (
        torch.__version__ >= "2.4"
        and torch.cuda.get_device_capability(cost.device) >= (8, 0)
        and is_installed("triton")
    )


def _padded_target_count(cost: Tensor, max_size: int, group_width: int) -> int:
    """Choose how many target columns every problem of one step is padded to.

    Args:
        cost: Any tensor on the device the solve runs on.
        max_size: Largest real target count in the step, at most ``group_width``.
        group_width: Queries per group.

    Returns:
        ``max_size``, or where kernels compile, ``max_size`` rounded up to a multiple of
        ``_COMPILED_TARGET_STEP`` and capped at ``group_width``.

    Examples:
        >>> _padded_target_count(torch.zeros(1), 3, 300)
        3
    """
    if not _solver_compiles_kernels(cost):
        return max_size
    rounded = -(-max_size // _COMPILED_TARGET_STEP) * _COMPILED_TARGET_STEP
    return min(rounded, group_width)


def _stack_padded(
    cost_matrices: list[Tensor],
    sizes: list[int],
    group_width: int,
    group_detr: int,
    max_size: int,
) -> Tensor:
    """Fold every ``(layer, image, group)`` problem into one uniformly shaped batch.

    Each image's target block is padded from its real count to ``max_size`` with a constant zero
    cost. Because ``max_size`` does not exceed ``group_width``, every feasible solution assigns all
    ``max_size`` columns exactly once, so a constant pad contributes the same amount to every
    arrangement and cannot change which assignment is optimal. Padded columns are discarded by the
    caller once the indices are back on the host.

    Args:
        cost_matrices: One ``[num_queries, sum(sizes)]`` compact cost matrix per layer.
        sizes: Each image's real target count, in batch order.
        group_width: Queries per group, shared by every layer here.
        group_detr: Number of query groups.
        max_size: Padded target count, from ``max(sizes)`` up to ``group_width``.

    Returns:
        ``[len(cost_matrices) * len(sizes) * group_detr, group_width, max_size]``, ordered
        layer-major, then image, then group.

    Examples:
        >>> import torch
        >>> _stack_padded([torch.ones(2, 3)], [1, 2], 2, 1, 2).shape
        torch.Size([2, 2, 2])
    """
    # For every (image, padded column) slot, the compact column it reads; a padding slot reads the
    # zero column appended below. Built on the host from `sizes`, so nothing waits for the device.
    size_per_image = torch.tensor(sizes, dtype=torch.int64).unsqueeze(1)
    first_column_per_image = size_per_image.cumsum(0) - size_per_image
    column_in_block = torch.arange(max_size).unsqueeze(0)
    source_columns = (
        torch.where(column_in_block < size_per_image, first_column_per_image + column_in_block, sum(sizes))
        .flatten()
        .to(cost_matrices[0].device, non_blocking=True)
    )
    # One gather covers every layer and image without a Python loop over either, and moving the result
    # into problem order (layer, image, group) copies it once more. On one L4, with up to 16 images and
    # 60 targets, this still ran faster than one slice assignment per layer and image.
    gathered = F.pad(torch.stack(cost_matrices), (0, 1)).index_select(2, source_columns)
    shaped = gathered.view(len(cost_matrices), group_detr, group_width, len(sizes), max_size)
    return shaped.permute(0, 3, 1, 2, 4).reshape(-1, group_width, max_size)


def _assign_padded(
    cost_matrices: list[Tensor],
    sizes: list[int],
    group_width: int,
    group_detr: int,
) -> list[list[tuple[Tensor, Tensor]]]:
    """Solve every layer in one batched call, then drop the padded columns on the host.

    Args:
        cost_matrices: One compact cost matrix per layer, all sharing ``group_width``.
        sizes: Each image's real target count, in batch order.
        group_width: Queries per group.
        group_detr: Number of query groups.

    Returns:
        One list per layer of per-image ``(row_indices, col_indices)`` CPU int64 tensor pairs.

    Examples:
        >>> import torch
        >>> costs = [torch.arange(8, dtype=torch.float32).reshape(4, 2)]
        >>> [(r.tolist(), c.tolist()) for r, c in _assign_padded(costs, [1, 1], 4, 1)[0]]
        [([0], [0]), ([0], [0])]
    """
    padded_size = _padded_target_count(cost_matrices[0], max(sizes), group_width)
    stacked = _stack_padded(cost_matrices, sizes, group_width, group_detr, padded_size)
    rows, cols = _solve_to_indices(stacked)

    # Everything below is host-side and stays vectorized: a per-problem Python loop here costs
    # more than the solve it is unpacking, since there is one problem per layer, image and group.
    size_per_problem = torch.tensor(sizes, dtype=cols.dtype).repeat_interleave(group_detr).repeat(len(cost_matrices))
    # Padded columns sit at or above their image's real target count.
    keep = cols < size_per_problem.unsqueeze(1)
    group_offset = torch.arange(rows.shape[0], dtype=rows.dtype) % group_detr * group_width
    # Problems are ordered layer, then image, then group, and boolean indexing preserves that
    # order, so each image's groups come out already concatenated in ascending group order.
    kept_rows = (rows + group_offset.unsqueeze(1))[keep]
    kept_cols = cols[keep]

    per_image = [group_detr * size for _ in cost_matrices for size in sizes]
    row_chunks = torch.split(kept_rows, per_image)
    col_chunks = torch.split(kept_cols, per_image)
    return [
        [
            (row_chunks[layer_index * len(sizes) + image_index], col_chunks[layer_index * len(sizes) + image_index])
            for image_index in range(len(sizes))
        ]
        for layer_index in range(len(cost_matrices))
    ]


def _assign_bucketed_by_size(
    cost_matrices: list[Tensor],
    sizes: list[int],
    group_widths: list[int],
    group_detr: int,
) -> list[list[tuple[Tensor, Tensor]]]:
    """Solve one batched call per distinct problem shape.

    The fallback for the two cases padding cannot serve: layers whose query counts differ, and
    target counts at or above ``group_width``, where ``min(group_width, targets)`` stops being the
    real target count and padded columns would no longer be separable from real ones.

    Args:
        cost_matrices: One compact cost matrix per layer.
        sizes: Each image's real target count, in batch order.
        group_widths: Each layer's queries per group.
        group_detr: Number of query groups.

    Returns:
        One list per layer of per-image ``(row_indices, col_indices)`` CPU int64 tensor pairs.

    Examples:
        >>> import torch
        >>> costs = [torch.arange(8, dtype=torch.float32).reshape(4, 2)]
        >>> [(r.tolist(), c.tolist()) for r, c in _assign_bucketed_by_size(costs, [1, 1], [4], 1)[0]]
        [([0], [0]), ([0], [0])]
    """
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)

    buckets: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for image_index, size in enumerate(sizes):
        for layer_index, group_width in enumerate(group_widths):
            for group_index in range(group_detr):
                buckets[(group_width, size)].append((layer_index, group_index, image_index))

    per_group_pairs: dict[tuple[int, int], list[tuple[Tensor, Tensor]]] = {
        (layer_index, image_index): [(torch.empty(0), torch.empty(0))] * group_detr
        for layer_index in range(len(cost_matrices))
        for image_index in range(len(sizes))
    }
    for (group_width, size), problems in buckets.items():
        stacked = torch.stack(
            [
                cost_matrices[layer_index][
                    group_index * group_width : (group_index + 1) * group_width,
                    offsets[image_index] : offsets[image_index] + size,
                ]
                for layer_index, group_index, image_index in problems
            ]
        )
        rows, cols = _solve_to_indices(stacked)
        for problem_index, (layer_index, group_index, image_index) in enumerate(problems):
            per_group_pairs[(layer_index, image_index)][group_index] = (rows[problem_index], cols[problem_index])

    results: list[list[tuple[Tensor, Tensor]]] = []
    for layer_index, group_width in enumerate(group_widths):
        layer_result: list[tuple[Tensor, Tensor]] = []
        for image_index in range(len(sizes)):
            rows, cols = per_group_pairs[(layer_index, image_index)][0]
            for group_index in range(1, group_detr):
                next_rows, next_cols = per_group_pairs[(layer_index, image_index)][group_index]
                rows = torch.cat([rows, next_rows + group_width * group_index])
                cols = torch.cat([cols, next_cols])
            layer_result.append((rows, cols))
        results.append(layer_result)
    return results


def assign_many_bucketed(
    cost_matrices: list[Tensor],
    sizes: list[int],
    group_detr: int,
) -> list[list[tuple[Tensor, Tensor]]]:
    """Solve every layer's compact cost matrix with as few batched device calls as possible.

    Folds every ``(layer, group, image)`` problem of one training step into a single call by
    padding to a common target count, since the solver's advantage grows steeply with the batched
    problem count. Callers are expected to route only CUDA work here; off CUDA the dependency
    resolves to the same SciPy solve behind extra bookkeeping. See the plan doc's M3 Item 2 notes.

    Examples:
        >>> import torch
        >>> costs = [torch.arange(8, dtype=torch.float32).reshape(4, 2)]
        >>> [(rows.tolist(), cols.tolist()) for rows, cols in assign_many_bucketed(costs, [1, 1], 1)[0]]
        [([0], [0]), ([0], [0])]

    Args:
        cost_matrices: One ``[num_queries, sum(sizes)]`` compact cost matrix per layer, all on the
            same device with the same dtype, as built by
            ``HungarianMatcher._compute_compact_detection_cost_matrix`` /
            ``_compute_stacked_compact_cost_matrices``. Any device is accepted; a non-CUDA
            accelerator tensor is moved to the host first (see below).
        sizes: Each image's real (unpadded) target count, in batch order, shared by every layer.
        group_detr: Number of query groups; ``num_queries`` must be evenly divisible by it.

    Returns:
        One list per layer (``cost_matrices`` order) of per-image ``(row_indices, col_indices)``
        CPU int64 tensor pairs, group-concatenated exactly like
        ``HungarianMatcher._assign_compact_cost_matrix``.

    Cost matrices must be finite: the solver runs without its input checks (see
    :func:`_solve_to_indices`).

    Raises:
        ValueError: If ``num_queries`` is not evenly divisible by ``group_detr``.
        ModuleNotFoundError: If ``torch_linear_assignment`` is missing, which means an install
            without the ``train`` extra reached a training-only code path.
    """
    # Query counts may differ between layers (`_match_many` accepts that), so each layer carries
    # its own group width rather than inheriting the first layer's.
    group_widths: list[int] = []
    for cost_matrix in cost_matrices:
        num_queries = cost_matrix.shape[0]
        if num_queries % group_detr != 0:
            raise ValueError(f"num_queries ({num_queries}) must be divisible by group_detr ({group_detr})")
        group_widths.append(num_queries // group_detr)

    # The dependency dispatches on `is_cuda`, and its non-CUDA branch hands the tensor straight to
    # `.numpy()` without moving it to the host, which raises on MPS. CUDA tensors are passed
    # through untouched so its own backend selection (and, on an unsupported GPU, its own host
    # fallback) applies; every other accelerator is moved here instead. CPU tensors are a no-op.
    if not cost_matrices[0].is_cuda:
        cost_matrices = [cost_matrix.cpu() for cost_matrix in cost_matrices]

    max_size = max(sizes)
    if max_size == 0:
        empty = torch.empty(0, dtype=torch.int64)
        return [[(empty, empty) for _ in sizes] for _ in cost_matrices]

    # Padding needs one shared group width, and needs `min(group_width, targets)` to still equal
    # the real target count so padded columns stay separable from real ones.
    if len(set(group_widths)) == 1 and max_size <= group_widths[0]:
        return _assign_padded(cost_matrices, sizes, group_widths[0], group_detr)
    return _assign_bucketed_by_size(cost_matrices, sizes, group_widths, group_detr)
