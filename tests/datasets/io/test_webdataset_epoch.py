# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for fixed-epoch worker planning over counted WebDataset shards.

Cover window flooring, disjoint coverage of ragged shards across ranks and workers, seeded tail rotation and oversized
manual quotas. Standard library and pytest only.
"""

from __future__ import annotations

from collections import Counter

import pytest

from rfdetr.datasets.webdataset._epoch import plan_worker_samples, worker_shard_ranges

Sample = tuple[int, int]


def _worker_samples(
    counts: tuple[int, ...], quotas: tuple[int, ...], *, rank: int, worker_id: int, seed: int | None
) -> list[Sample]:
    """Expand one worker's spans into ``(shard, local_index)`` samples.

    Examples:
        >>> _worker_samples((2, 3), (2, 2), rank=0, worker_id=1, seed=None)
        [(1, 0), (1, 1)]
    """
    spans = worker_shard_ranges(counts, quotas, rank=rank, worker_id=worker_id, seed=seed)
    return [(shard, index) for shard, start, stop in spans for index in range(start, stop)]


def _epoch_samples(
    counts: tuple[int, ...], quotas: tuple[int, ...], *, world_size: int, seed: int | None
) -> list[Sample]:
    """Concatenate every rank's workers' samples, ranks first.

    Examples:
        >>> _epoch_samples((2, 3), (1, 1), world_size=2, seed=None)
        [(0, 0), (0, 1), (1, 0), (1, 1)]
    """
    return [
        sample
        for rank in range(world_size)
        for worker_id in range(len(quotas))
        for sample in _worker_samples(counts, quotas, rank=rank, worker_id=worker_id, seed=seed)
    ]


@pytest.mark.parametrize(
    ("total", "num_workers", "expected"),
    [
        pytest.param(70, 3, (12, 12, 8), id="uneven-batches-across-workers"),
        pytest.param(16, 3, (4, 4, 0), id="more-workers-than-batches"),
        pytest.param(16, 0, (8,), id="main-process"),
        pytest.param(31, 2, (4, 4), id="incomplete-window-dropped"),
    ],
)
def test_plan_floors_only_the_incomplete_global_window(total: int, num_workers: int, expected: tuple[int, ...]) -> None:
    """Each rank gets whole accumulation windows; workers split batches by quotient and remainder."""
    quotas = plan_worker_samples(total, batch_size=4, num_workers=num_workers, world_size=2, grad_accum_steps=2)
    assert quotas == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"total_samples": 15}, id="split-below-one-window"),
        pytest.param({"batch_size": 0}, id="zero-batch-size"),
        pytest.param({"num_workers": -1}, id="negative-workers"),
        pytest.param({"world_size": 0}, id="zero-world-size"),
        pytest.param({"grad_accum_steps": 0}, id="zero-accumulation"),
    ],
)
def test_plan_rejects_invalid_plans(kwargs: dict[str, int]) -> None:
    """A split below one global window, or an out-of-range size, is rejected."""
    arguments = {"total_samples": 16, "batch_size": 4, "num_workers": 1, "world_size": 2, "grad_accum_steps": 2}
    with pytest.raises(ValueError):
        plan_worker_samples(**{**arguments, **kwargs})


@pytest.mark.parametrize("seed", [None, 5])
def test_ragged_shards_split_disjointly_across_ranks_and_workers(seed: int | None) -> None:
    """Ragged shards give every worker its exact quota, with no sample read twice."""
    counts = (7, 0, 3, 11, 1, 5)
    quotas = plan_worker_samples(27, batch_size=2, num_workers=4, world_size=2, grad_accum_steps=2)
    assert quotas == (4, 4, 2, 2)
    for rank in range(2):
        for worker_id, quota in enumerate(quotas):
            assert len(_worker_samples(counts, quotas, rank=rank, worker_id=worker_id, seed=seed)) == quota
    samples = _epoch_samples(counts, quotas, world_size=2, seed=seed)
    assert len(samples) == len(set(samples)) == 24
    if seed is None:
        packed = [(shard, index) for shard, count in enumerate(counts) for index in range(count)]
        assert samples == packed[:24]


def test_seed_rotates_the_dropped_tail_on_a_single_shard() -> None:
    """Seeds are reproducible, and different seeds drop different tail samples."""
    quotas = plan_worker_samples(10, batch_size=3, num_workers=1, world_size=1, grad_accum_steps=1)
    assert quotas == (9,)
    dropped = set()
    for seed in range(10):
        seen = _worker_samples((10,), quotas, rank=0, worker_id=0, seed=seed)
        assert seen == _worker_samples((10,), quotas, rank=0, worker_id=0, seed=seed)
        (missing,) = set(range(10)) - {index for _, index in seen}
        dropped.add(missing)
    assert len(dropped) > 1


def test_oversized_manual_quota_circles_the_split() -> None:
    """A manual quota beyond the split wraps around; a zero quota reads nothing."""
    samples = _worker_samples((2, 3), (12, 0), rank=0, worker_id=0, seed=None)
    assert Counter(samples) == {(0, 0): 3, (0, 1): 3, (1, 0): 2, (1, 1): 2, (1, 2): 2}
    assert list(worker_shard_ranges((2, 3), (12, 0), rank=0, worker_id=1, seed=None)) == []
    with pytest.raises(ValueError, match="has none"):
        list(worker_shard_ranges((0,), (1,), rank=0, worker_id=0, seed=None))
