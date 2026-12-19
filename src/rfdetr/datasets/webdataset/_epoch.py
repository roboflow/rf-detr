# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Plan fixed training epochs over counted WebDataset shards.

Purpose: Give every DataLoader worker of every rank a disjoint range of samples, independent of archive sizes, while
each rank runs only complete optimizer windows. Scope: pure arithmetic over per-shard sample counts. Usage: plan quotas
with plan_worker_samples, then read a worker's spans with worker_shard_ranges. Outputs: per-worker quotas and (shard,
start, stop) spans. Failure: rejects invalid plans and splits smaller than one global optimizer window. Used by:
webdataset load.
"""

from __future__ import annotations

import random
from collections.abc import Iterator


def plan_worker_samples(
    total_samples: int,
    *,
    batch_size: int,
    num_workers: int,
    world_size: int,
    grad_accum_steps: int,
) -> tuple[int, ...]:
    """Plan the samples each DataLoader worker of one rank yields in a fixed training epoch.

    Only the incomplete global optimizer window is dropped: every rank runs
    ``total_samples // (world_size * batch_size * grad_accum_steps) * grad_accum_steps`` full batches, split across
    ``max(1, num_workers)`` workers by quotient and remainder. Quotas may be zero; every rank gets the same quotas.

    Args:
        total_samples: Samples in the split.
        batch_size: Samples per micro-batch on one rank.
        num_workers: DataLoader workers per rank; ``0`` reads in the main process as one worker.
        world_size: Number of distributed ranks.
        grad_accum_steps: Micro-batches accumulated per optimizer step.

    Returns:
        Samples per worker, in worker order, each a multiple of *batch_size*.

    Raises:
        ValueError: If a size is out of range or *total_samples* cannot fill one global optimizer window.

    Examples:
        >>> plan_worker_samples(70, batch_size=4, num_workers=3, world_size=2, grad_accum_steps=2)
        (12, 12, 8)
    """
    if batch_size < 1 or world_size < 1 or grad_accum_steps < 1 or num_workers < 0:
        raise ValueError(
            f"Invalid epoch plan: batch_size={batch_size}, world_size={world_size} and "
            f"grad_accum_steps={grad_accum_steps} must be positive and num_workers={num_workers} non-negative."
        )
    window = world_size * batch_size * grad_accum_steps
    if total_samples < window:
        raise ValueError(
            f"{total_samples} sample(s) cannot fill one optimizer window of {window} "
            f"({world_size} rank(s) x batch {batch_size} x {grad_accum_steps} accumulation step(s))."
        )
    workers = max(1, num_workers)
    quotient, remainder = divmod(total_samples // window * grad_accum_steps, workers)
    return tuple((quotient + (worker < remainder)) * batch_size for worker in range(workers))


def worker_shard_ranges(
    counts: tuple[int, ...],
    worker_samples: tuple[int, ...],
    *,
    rank: int,
    worker_id: int,
    seed: int | None,
) -> Iterator[tuple[int, int, int]]:
    """Yield the shard spans one worker of one rank reads in an epoch.

    The split is one circular sample stream: packing order from shard 0 when *seed* is ``None``; otherwise
    ``random.Random(seed)`` shuffles whole shards and picks a circular start, identically on every rank and worker,
    so the dropped tail moves between epochs even on a single shard. Rank ``r`` owns the run of
    ``sum(worker_samples)`` samples starting at ``r * sum(worker_samples)``, and this worker's run follows the quotas
    of the workers before it. Planned quotas never repeat a sample; an oversized manual quota circles the stream.

    Args:
        counts: Samples per shard, in index order.
        worker_samples: Samples each worker of a rank yields, as from :func:`plan_worker_samples`.
        rank: Distributed rank.
        worker_id: DataLoader worker id, an index into *worker_samples*.
        seed: Shared epoch seed, or ``None`` for packing order.

    Yields:
        ``(shard, start, stop)``: shard index in *counts*, inclusive local start and exclusive local stop. A zero
        quota yields nothing.

    Raises:
        ValueError: If a non-zero quota is requested from a split with no samples.

    Examples:
        >>> list(worker_shard_ranges((3, 4, 5), (4, 2), rank=1, worker_id=0, seed=None))
        [(1, 3, 4), (2, 0, 3)]
    """
    quota = worker_samples[worker_id]
    if not quota:
        return
    total = sum(counts)
    if not total:
        raise ValueError(f"Worker {worker_id} needs {quota} sample(s), but the split has none.")
    order = list(range(len(counts)))
    offset = 0
    if seed is not None:
        rng = random.Random(seed)
        rng.shuffle(order)
        offset = rng.randrange(total)
    position = (offset + rank * sum(worker_samples) + sum(worker_samples[:worker_id])) % total
    slot = 0
    while position >= counts[order[slot]]:
        position -= counts[order[slot]]
        slot += 1
    while quota:
        shard = order[slot]
        stop = min(counts[shard], position + quota)
        if stop > position:
            yield shard, position, stop
            quota -= stop - position
        position = 0
        slot = (slot + 1) % len(order)
