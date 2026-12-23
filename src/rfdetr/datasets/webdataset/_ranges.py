# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Read an exact sample range of one WebDataset tar shard, starting from a recorded seek point."""

from __future__ import annotations

import tarfile
from collections.abc import Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from rfdetr.datasets.webdataset.index import _sample_key

__doctest_requires__ = {"iter_shard_range": ["webdataset"]}


def iter_shard_range(
    path: Path, url: str, start: int, stop: int, seek_point: tuple[int, int], *, first_position: int | None = None
) -> Iterator[dict[str, Any]]:
    """Yield shard-local samples ``[start, stop)`` of one tar shard as raw WebDataset samples.

    Parsing starts at ``seek_point``'s byte offset and uses ``webdataset``'s own tar iteration and key grouping, so
    each sample is the dict ``webdataset.WebDataset`` would produce (``__key__``, ``__url__`` and one bytes entry per
    member extension). Samples between the seek point and *start* are read and dropped, at most
    ``SEEK_STRIDE - 1`` of them on a pack with seek points; key grouping also reads the first member after the
    range. *path* is the only file opened and is closed when the iterator is exhausted, fails or is closed.

    Args:
        path: Shard file, already resolved inside the shard directory by the caller.
        url: Value recorded as each sample's ``__url__``.
        start: Shard-local ordinal of the first sample to yield.
        stop: Shard-local ordinal one past the last sample to yield.
        seek_point: ``(ordinal, byte_offset)`` from :meth:`~rfdetr.datasets.webdataset.index.ShardIndex.seek_point`.
        first_position: Position in the whole split of the shard's sample ``0``, or ``None`` to trust the index.
            When given, every sample read from the seek point on must carry the ``__key__`` the packer gives its
            split position (:func:`~rfdetr.datasets.webdataset.index._sample_key`). A tar member header does not
            say which sample it belongs to, so a seek point on another sample's header, or a sample missing from
            the shard, is caught only by the keys.

    Yields:
        Exactly ``stop - start`` raw samples, in shard order.

    Raises:
        tarfile.ReadError: If the shard is truncated or corrupt before sample ``stop - 1``, the seek point does not
            land on a member header, or a sample read does not carry the key of its position: a short or shifted
            range is an error, never a shorter epoch or a repeated sample.

    Examples:
        >>> import io, tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     shard = Path(tmp) / "s.tar"
        ...     with tarfile.open(shard, "w") as tar:
        ...         for name in ("0.jpg", "0.json", "1.jpg", "1.json", "2.jpg", "2.json"):
        ...             info = tarfile.TarInfo(name)
        ...             info.size = len(name)
        ...             tar.addfile(info, io.BytesIO(name.encode()))
        ...     samples = list(iter_shard_range(shard, "file:s.tar", 1, 3, (1, 2048)))  # 2 members x 1024 bytes
        >>> [(sample["__key__"], sample["jpg"], sample["json"]) for sample in samples]
        [('1', b'1.jpg', b'1.json'), ('2', b'2.jpg', b'2.json')]
    """
    # Imported here: webdataset is the optional `data` extra, which only streaming callers install.
    from webdataset.tariterators import group_by_keys, tar_file_expander

    ordinal, offset = seek_point
    yielded = 0
    with path.open("rb") as handle:
        handle.seek(offset)
        samples = group_by_keys(tar_file_expander([{"url": url, "stream": handle}]))
        try:
            for position, sample in enumerate(islice(samples, stop - ordinal), start=ordinal):
                if first_position is not None and sample["__key__"] != _sample_key(first_position + position):
                    raise tarfile.ReadError(
                        f"shard position {position} holds sample {sample['__key__']!r}, not "
                        f"{_sample_key(first_position + position)!r}; the index does not match the shard, re-pack "
                        "the split."
                    )
                if position >= start:
                    yield sample
                    yielded += 1
        except tarfile.TarError as exc:
            detail = exc.args[0] if exc.args else exc  # webdataset appends its stream and URL to args
            raise tarfile.ReadError(f"{url}: reading samples [{start}, {stop}) from byte {offset}: {detail}") from exc
    if yielded != stop - start:
        raise tarfile.ReadError(
            f"{url}: shard ended after {yielded} of the {stop - start} samples in [{start}, {stop}); the shard is "
            "truncated or does not match its index, re-pack the split."
        )
