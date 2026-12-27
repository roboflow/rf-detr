# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""WebDataset shard-index schema, validation and on-disk access.

Purpose: Define the stable contract shared by packing and streaming WebDataset splits. Scope: shard names, split
validation, index serialization and loading, including optional per-shard sample seek points. Usage: import ShardIndex
and read_shard_index from this module. Outputs: parsed or serialized JSON index data and verified shard-relative paths.
Failure: rejects malformed names, incompatible schemas, inconsistent sample counts or seek points, and unavailable split
indexes. Used by: webdataset pack, load, RF-DETR dataset construction and the CLI.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from rfdetr.datasets.coco import filter_parent_categories

#: Schema version stamped into every shard index, so a future format change can be rejected with a clear message.
INDEX_VERSION = 1

#: Default shard size target in bytes (~100 MB), the size range WebDataset is tuned for.
DEFAULT_MAX_SHARD_BYTES = 100 * 1024 * 1024

#: Samples between consecutive seek points the packer records in each shard.
SEEK_STRIDE = 64

#: POSIX tar block size; every tar member header, and so every seek point, starts on a multiple of it.
TAR_BLOCK_BYTES = 512

#: Supported image extensions written to and decoded from shards.
IMAGE_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png", "webp", "bmp")

CategoryIdPolicy = Literal["remap", "raw"]


def _parse_category_id(value: object) -> int:
    """Read an integer category ID, including exact numeric encodings used by existing packs."""
    # JSON floating-point tokens can round to an integer before they reach this function.
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{value!r} is not an integer category ID.")
    return int(value)


def category_names_by_label(categories: Iterable[dict[str, Any]], cat2label: dict[int, int] | None) -> list[str]:
    """Return category names indexed by the label the dataset emits for them.

    Every entry sits at its own label index, so ``names[label]`` is always the emitted label's name. Under a
    ``"remap"`` mapping that is the contiguous 0-based index; with no mapping (``"raw"``) it is the source
    ``category_id`` itself — raw labels skip whatever gaps the id range has, so the list carries an empty string at
    every skipped index rather than shifting later names down to fill the gap. A mapping whose labels leave a slot
    unnamed gets the same empty-string placeholder.

    Args:
        categories: COCO ``categories`` entries; ``id`` and ``name`` are read from each.
        cat2label: ``category_id`` to label-index mapping, or ``None`` when source ids are used as labels.

    Returns:
        The category names, indexed by label, with an empty string at every label with no category.

    Examples:
        >>> categories = [{"id": 3, "name": "cat"}, {"id": 9, "name": "dog"}]
        >>> category_names_by_label(categories, {3: 0, 9: 1})
        ['cat', 'dog']
        >>> category_names_by_label(categories, None)
        ['', '', '', 'cat', '', '', '', '', '', 'dog']
        >>> category_names_by_label(categories, {3: 0, 9: 2})
        ['cat', '', 'dog']
        >>> category_names_by_label([], None), category_names_by_label(categories, {})
        ([], [])
    """
    names_by_id = {int(category["id"]): str(category["name"]) for category in categories}
    if cat2label is None:
        if not names_by_id:
            return []
        names = [""] * (max(names_by_id) + 1)
        for category_id, name in names_by_id.items():
            names[category_id] = name
        return names
    if not cat2label:
        return []
    names = [""] * (max(cat2label.values()) + 1)
    for category_id, label in cat2label.items():
        if category_id in names_by_id:
            names[label] = names_by_id[category_id]
    return names


def resolve_within(base: Path, name: str) -> Path:
    """Resolve *name* under *base*, rejecting any path that escapes it.

    Shard file names come from ordinary on-disk JSON. Both shard reading and
    stale-shard cleanup trust those entries, so traversal must fail before an
    open or unlink reaches a path outside the shard directory.

    Args:
        base: Directory *name* must resolve inside.
        name: Untrusted path-like string taken from a shard index.

    Returns:
        The resolved absolute path to *name* under *base*.

    Raises:
        ValueError: If *name* is absolute or resolves outside *base*.

    Examples:
        >>> resolve_within(Path("/data/shards"), "train-000000.tar").name
        'train-000000.tar'
        >>> resolve_within(Path("/data/shards"), "../../etc/passwd")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: shard entry '../../etc/passwd' resolves outside ...shards.
    """
    base_resolved = base.resolve()
    candidate = (base / name).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise ValueError(f"shard entry {name!r} resolves outside {base}.")
    return candidate


def _file_identity(path: Path) -> tuple[int, int]:
    """Return the device and inode numbers of the file *path* reaches, equal for every spelling of its name.

    Raises:
        FileNotFoundError: If *path* does not exist.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = (Path(tmp) / "a.tar").write_bytes(b"shard")
        ...     _file_identity(Path(tmp) / "a.tar") == _file_identity(Path(tmp) / ".." / Path(tmp).name / "a.tar")
        True
    """
    status = path.stat()
    return status.st_dev, status.st_ino


def _validate_split_name(split: str) -> str:
    """Reject a split name that could escape the shard directory as a path component.

    *split* becomes part of a shard or index file name with no other sanitisation, so a value containing a path
    separator or a ``..`` segment would let :func:`_shard_name`/:func:`index_name` resolve outside the shard
    directory — writing shards outside ``output_dir`` when packing, or reading an index from outside ``shard_dir``
    when loading.

    Args:
        split: Split name supplied by a caller (CLI argument or library call).

    Returns:
        *split*, unchanged, once validated.

    Raises:
        ValueError: If *split* is empty, contains a path separator or a ``.``/``..`` segment, or carries a
            glob metacharacter. The last one matters because the name is also matched against existing shard
            files: a split called ``*`` would match — and then delete — the shards of every other split.

    Examples:
        >>> _validate_split_name("train")
        'train'
        >>> _validate_split_name("../escape")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: split '../escape' must not contain a path separator, drive prefix, or '..'.
    """
    if not split or "/" in split or "\\" in split or ":" in split or split in (".", ".."):
        raise ValueError(f"split {split!r} must not contain a path separator, drive prefix, or '..'.")
    forbidden = sorted(set("*?[]") & set(split))
    if forbidden:
        raise ValueError(
            f"split {split!r} must not contain {''.join(forbidden)}: the name is matched against existing shard "
            "files, so a glob metacharacter would reach other splits' shards."
        )
    return split


def _shard_name(split: str, index: int, generation: str | None = None) -> str:
    """Return the file name of shard *index* of *split*.

    Args:
        split: Split name the shard belongs to.
        index: Zero-based shard number.
        generation: Token identifying one pack run. Included in the name so that re-packing a split writes new
            files instead of overwriting the ones the published index still points at.

    Returns:
        Shard file name.

    Raises:
        ValueError: If *split* would escape the shard directory (see :func:`_validate_split_name`).

    Examples:
        >>> _shard_name("train", 7)
        'train-000007.tar'
        >>> _shard_name("train", 7, "a1b2c3d4")
        'train-a1b2c3d4-000007.tar'
    """
    _validate_split_name(split)
    if generation is None:
        return f"{split}-{index:06d}.tar"
    return f"{split}-{generation}-{index:06d}.tar"


def index_name(split: str) -> str:
    """Return the file name of the shard index of *split*.

    Args:
        split: Split name the index describes.

    Returns:
        Index file name, relative to the shard directory.

    Raises:
        ValueError: If *split* would escape the shard directory (see :func:`_validate_split_name`).

    Examples:
        >>> index_name("val")
        'val-index.json'
    """
    _validate_split_name(split)
    return f"{split}-index.json"


def _sample_key(position: int) -> str:
    """Return the WebDataset ``__key__`` the packer gives the sample at *position* of the whole split.

    Keys number a split's samples in packing order, across shards, so a reader that seeks into a shard can check that
    it landed on the sample the index places there.

    Args:
        position: Zero-based position of the sample in the split, in packing order.

    Returns:
        The member basename shared by the sample's image and ``.json`` sidecar.

    Examples:
        >>> _sample_key(64)
        '00000064'
    """
    return f"{position:08d}"


def _validate_samples_per_shard(samples_per_shard: tuple[int, ...], shards: tuple[str, ...], num_samples: int) -> None:
    """Reject per-shard counts that disagree with the shard list or total; an empty tuple (older packs) passes.

    Examples:
        >>> _validate_samples_per_shard((), ("a.tar",), 7)
        >>> _validate_samples_per_shard((3, 4), ("a.tar", "b.tar"), 8)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: Shard index samples_per_shard (2 counts summing to 7) must hold ... num_samples (8); re-pack ...
    """
    if samples_per_shard and (
        len(samples_per_shard) != len(shards) or min(samples_per_shard) <= 0 or sum(samples_per_shard) != num_samples
    ):
        raise ValueError(
            f"Shard index samples_per_shard ({len(samples_per_shard)} counts summing to {sum(samples_per_shard)}) "
            f"must hold one positive count per shard summing to num_samples ({num_samples}); re-pack the split."
        )


def _parse_seek_points(
    payload: dict[str, Any], shards: tuple[str, ...], samples_per_shard: tuple[int, ...]
) -> tuple[int, tuple[tuple[int, ...], ...]]:
    """Return the validated ``(seek_stride, seek_offsets)`` of *payload*, or ``(0, ())`` when it records none.

    A reader seeks straight to these offsets, so each shard needs one per started stride: integers starting at 0,
    strictly increasing, on tar block boundaries.

    Examples:
        >>> _parse_seek_points({}, ("a.tar",), (3,))
        (0, ())
        >>> _parse_seek_points({"seek_stride": 2, "seek_offsets": [[0, 2048]]}, ("a.tar",), (3,))
        (2, ((0, 2048),))
    """
    if "seek_stride" not in payload and "seek_offsets" not in payload:
        return 0, ()
    stride, offsets = payload.get("seek_stride"), payload.get("seek_offsets")
    if type(stride) is not int or stride <= 0 or not isinstance(offsets, list) or len(offsets) != len(shards):
        raise ValueError(
            "Shard index seek_stride must be a positive integer and seek_offsets one list per shard; re-pack the split."
        )
    if shards and not samples_per_shard:
        raise ValueError("Shard index records seek_offsets without samples_per_shard; re-pack the split.")
    for name, count, anchors in zip(shards, samples_per_shard, offsets):
        expected = -(-count // stride)
        if not (
            isinstance(anchors, list)
            and len(anchors) == expected
            and all(type(offset) is int and offset % TAR_BLOCK_BYTES == 0 for offset in anchors)
            and anchors[0] == 0
            and all(earlier < later for earlier, later in zip(anchors, anchors[1:]))
        ):
            raise ValueError(
                f"Shard index seek_offsets for {name} must be {expected} increasing {TAR_BLOCK_BYTES}-byte-aligned "
                "integers starting at 0; re-pack the split."
            )
    return stride, tuple(tuple(anchors) for anchors in offsets)


def _entries_without_null(payload: dict[str, Any], field: str, source: str = "Shard index") -> list[Any]:
    """Return the list *payload* records under *field*, or an empty list when the field is absent.

    *source* names where *payload* came from in the error.

    Raises:
        ValueError: If the field is not a list or holds a null entry.

    Examples:
        >>> _entries_without_null({"annotated_category_ids": [3, 9]}, "annotated_category_ids")
        [3, 9]
        >>> _entries_without_null({"categories": None}, "categories")
        Traceback (most recent call last):
            ...
        ValueError: Shard index categories must be a list without null entries; re-pack the split.
    """
    entries = payload.get(field, [])
    if not isinstance(entries, list) or None in entries:
        raise ValueError(f"{source} {field} must be a list without null entries; re-pack the split.")
    return entries


@dataclass(frozen=True)
class ShardIndex:
    """Everything a reader needs about one packed split without opening a shard.

    Args:
        split: Split name, matching the shard and index file names.
        shards: Shard file names in packing order, relative to the index's directory.
        num_samples: Total samples across all shards.
        categories: COCO ``categories`` entries copied verbatim from the source annotation file.
        annotated_category_ids: Category ids carrying at least one annotation in this split.
        category_ids: ``"remap"`` when labels are contiguous 0-based indices, ``"raw"`` when they are the source
            ``category_id`` values.
        samples_per_shard: Sample count of each shard, aligned by position with *shards*. Shards are cut by byte
            size, not sample count, so this can vary widely between shards of the same split; an empty tuple means
            the index predates this field (or was built without it), and readers fall back to assuming a uniform
            split.
        seek_stride: Samples between consecutive seek points of a shard, or ``0`` when the index records none.
        seek_offsets: Per shard, aligned with *shards*, the byte offset of the first member header of samples
            ``0``, ``seek_stride``, ``2 * seek_stride``, ... — every seek point is a tar block boundary where a
            reader can start parsing the archive mid-shard. Empty when the index records none (every pack written
            before seek points existed); :meth:`seek_point` then directs readers to the start of the shard.
    """

    split: str
    shards: tuple[str, ...]
    num_samples: int
    categories: tuple[dict[str, Any], ...]
    annotated_category_ids: tuple[int, ...]
    category_ids: CategoryIdPolicy
    samples_per_shard: tuple[int, ...] = ()
    seek_stride: int = 0
    seek_offsets: tuple[tuple[int, ...], ...] = ()

    def to_json(self) -> dict[str, Any]:
        """Return the JSON-serialisable form written to disk.

        Returns:
            Mapping stamped with :data:`INDEX_VERSION`. ``seek_stride`` and ``seek_offsets`` are written only when
            the index records seek points, so an index without them serialises exactly as before they existed.

        Examples:
            >>> index = ShardIndex("val", ("val-000000.tar",), 1, ({"id": 1, "name": "a"},), (1,), "remap", (1,))
            >>> index.to_json()["num_samples"], "seek_offsets" in index.to_json()
            (1, False)
            >>> ShardIndex("val", ("val-000000.tar",), 1, (), (), "remap", (1,), 64, ((0,),)).to_json()["seek_offsets"]
            [[0]]
        """
        payload: dict[str, Any] = {
            "version": INDEX_VERSION,
            "split": self.split,
            "shards": list(self.shards),
            "num_samples": self.num_samples,
            "categories": list(self.categories),
            "annotated_category_ids": list(self.annotated_category_ids),
            "category_ids": self.category_ids,
            "samples_per_shard": list(self.samples_per_shard),
        }
        if self.seek_stride:
            payload["seek_stride"] = self.seek_stride
            payload["seek_offsets"] = [list(anchors) for anchors in self.seek_offsets]
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> ShardIndex:
        """Rebuild an index from its on-disk mapping.

        Args:
            payload: Parsed index JSON.

        Returns:
            The reconstructed index.

        Raises:
            ValueError: If *payload* is not a JSON object, the index was written by an incompatible schema version,
                declares an unknown category policy, records shards that are not a list of distinct file names or a
                total sample count that is not a non-negative integer, records per-shard sample counts that are not
                a list of integers or do not match its shard list or total (see
                :func:`_validate_samples_per_shard`), records malformed seek points (see
                :func:`_parse_seek_points`), or records categories or annotated category ids that are not a list or
                hold a null entry, or if an annotated category ID is neither an integer nor an integer string.

        Examples:
            >>> payload = {
            ...     "version": 1, "split": "val", "shards": ["val-000000.tar"], "num_samples": 1,
            ...     "categories": [{"id": 1, "name": "a"}], "annotated_category_ids": [1], "category_ids": "remap",
            ... }
            >>> ShardIndex.from_json(payload).split
            'val'
        """
        if not isinstance(payload, dict):
            raise ValueError(
                f"A shard index must be a JSON object, not {type(payload).__name__}; "
                "re-pack the dataset with the current packer."
            )
        # Fields are type-checked before use, as samples_per_shard is below: int() and tuple() raise TypeError on a
        # JSON null, which callers that handle a bad index as ValueError (the packer's previous-index read) miss.
        version = payload.get("version", 0)
        if type(version) is not int or version != INDEX_VERSION:
            raise ValueError(
                f"Shard index schema version {version!r} is not supported by this RF-DETR release "
                f"(expected {INDEX_VERSION}); re-pack the dataset with the current packer."
            )
        policy = payload.get("category_ids", "remap")
        if policy not in ("remap", "raw"):
            raise ValueError(f"Shard index declares unknown category_ids policy {policy!r}; expected 'remap' or 'raw'.")
        raw_shards = payload.get("shards")
        if not isinstance(raw_shards, list) or any(type(shard) is not str for shard in raw_shards):
            raise ValueError("Shard index shards must be a list of shard file names; re-pack the split.")
        seen_shards: set[str] = set()
        for shard in raw_shards:
            if shard in seen_shards:
                raise ValueError(
                    f"Shard index lists {shard} more than once, so a reader would yield their samples "
                    "twice; re-pack the split."
                )
            seen_shards.add(shard)
        shards = tuple(raw_shards)
        num_samples = payload.get("num_samples")
        if type(num_samples) is not int or num_samples < 0:
            raise ValueError(
                f"Shard index num_samples must be a non-negative integer, got {num_samples!r}; re-pack the split."
            )
        if num_samples > 0 and not shards:
            raise ValueError(f"Shard index declares {num_samples} samples but lists no shards. Re-pack the split.")
        raw_counts = payload.get("samples_per_shard", [])
        # Checked before use: int() would turn 1.9 into 1 and true into 1, and leave null to raise a TypeError.
        if not isinstance(raw_counts, list) or any(type(count) is not int for count in raw_counts):
            raise ValueError(
                f"Shard index samples_per_shard must be a list of integer sample counts, got {raw_counts!r}; "
                "re-pack the split."
            )
        samples_per_shard = tuple(raw_counts)
        _validate_samples_per_shard(samples_per_shard, shards, num_samples)
        seek_stride, seek_offsets = _parse_seek_points(payload, shards, samples_per_shard)
        raw_annotated_ids = _entries_without_null(payload, "annotated_category_ids")
        try:
            annotated_ids = tuple(_parse_category_id(category_id) for category_id in raw_annotated_ids)
        except ValueError as error:
            raise ValueError(
                f"Shard index annotated_category_ids must hold integer category ids ({error}); re-pack the split."
            ) from error
        return cls(
            split=str(payload["split"]),
            shards=shards,
            num_samples=num_samples,
            categories=tuple(_entries_without_null(payload, "categories")),
            annotated_category_ids=annotated_ids,
            category_ids=policy,
            samples_per_shard=samples_per_shard,
            seek_stride=seek_stride,
            seek_offsets=seek_offsets,
        )

    def seek_point(self, shard: int, start: int) -> tuple[int, int]:
        """Return the last seek point of shard *shard* at or before its shard-local sample *start*.

        Args:
            shard: Position of the shard in :attr:`shards`.
            start: Shard-local ordinal of the first sample wanted.

        Returns:
            ``(ordinal, byte_offset)`` of the sample whose image header starts at ``byte_offset``; ``(0, 0)``, the
            start of the shard, when the index records no seek points.

        Examples:
            >>> index = ShardIndex("t", ("t-0.tar", "t-1.tar"), 130, (), (), "remap", (100, 30), 64, ((0, 4096), (0,)))
            >>> index.seek_point(0, 63), index.seek_point(0, 64), index.seek_point(0, 99), index.seek_point(1, 5)
            ((0, 0), (64, 4096), (64, 4096), (0, 0))
            >>> ShardIndex("t", ("t-0.tar",), 3, (), (), "remap", (3,)).seek_point(0, 2)
            (0, 0)
        """
        if not self.seek_stride:
            return 0, 0
        anchors = self.seek_offsets[shard]
        position = min(start // self.seek_stride, len(anchors) - 1)
        return position * self.seek_stride, anchors[position]

    def cat2label(self) -> dict[int, int] | None:
        """Return the ``category_id`` to label-index mapping implied by this index.

        Mirrors :class:`~rfdetr.datasets.coco.CocoDetection`'s detection branch: unannotated grouping categories are
        dropped by :func:`~rfdetr.datasets.coco.filter_parent_categories` before indices are assigned, so a synthetic
        Roboflow root category consumes no output slot.

        Returns:
            The mapping, or ``None`` when the index declares the ``"raw"`` policy and source ids are used as labels.

        Examples:
            >>> categories = ({"id": 3, "name": "a"}, {"id": 9, "name": "b"})
            >>> ShardIndex("t", (), 0, categories, (3, 9), "remap").cat2label()
            {3: 0, 9: 1}
            >>> ShardIndex("t", (), 0, categories, (3, 9), "raw").cat2label() is None
            True
        """
        if self.category_ids == "raw":
            return None
        kept = filter_parent_categories(list(self.categories), set(self.annotated_category_ids))
        return {int(category["id"]): label for label, category in enumerate(kept)}

    def class_names(self) -> list[str]:
        """Return the category names in label order, as a reader of this split would emit them.

        The packed index is the only place a shard stream keeps its category list, so this is what
        :attr:`~rfdetr.datasets.webdataset.load.WebDatasetDetection.class_names` reports for a train split and what
        :meth:`~rfdetr.detr.RFDETR.train` records before the datamodule has built one. See
        :func:`category_names_by_label` for the ``"remap"`` versus ``"raw"`` layout.

        Returns:
            The category names, indexed by label, with an empty string at every label with no category.

        Examples:
            >>> categories = ({"id": 3, "name": "a"}, {"id": 9, "name": "b"})
            >>> ShardIndex("t", (), 0, categories, (3, 9), "remap").class_names()
            ['a', 'b']
            >>> ShardIndex("t", (), 0, categories, (3, 9), "raw").class_names()
            ['', '', '', 'a', '', '', '', '', '', 'b']
        """
        return category_names_by_label(self.categories, self.cat2label())


class WebDatasetSplitUnavailableError(FileNotFoundError):
    """Raised when a shard directory carries no index for the requested split.

    A subclass of :class:`FileNotFoundError`, so callers that only care that the split is missing keep working, while
    :meth:`~rfdetr.training.module_data.RFDETRDataModule._build_test_dataset` can tell "this split was never packed"
    apart from any other missing file and fall back to ``val`` rather than aborting the run.
    """


def read_shard_index(shard_dir: str | Path, split: str) -> ShardIndex:
    """Load the shard index of *split* from *shard_dir*.

    Args:
        shard_dir: Directory holding the shards and their index files.
        split: Split name to read.

    Returns:
        The parsed index.

    Raises:
        WebDatasetSplitUnavailableError: If the split has no index file in *shard_dir*.
        ValueError: If the index is malformed (see :meth:`ShardIndex.from_json`), records another split, or lists one
            file under two names.
    """
    path = Path(shard_dir) / index_name(split)
    if not path.exists():
        raise WebDatasetSplitUnavailableError(
            f"No WebDataset index for split {split!r} at {path}. "
            f"Pack the split first: python -m rfdetr.cli.webdataset --split {split} ..."
        )
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    index = ShardIndex.from_json(payload)
    if index.split != split:
        raise ValueError(
            f"{path} is named for split {split!r} but its own recorded split is {index.split!r} — "
            "the index file was likely copied or renamed rather than produced by packing this split; "
            "repack it instead of renaming an existing index."
        )
    # Compared as files: only the disk knows whether "A.TAR" or "link/../a.tar" is "a.tar" under another name.
    names_by_file: dict[tuple[int, int], str] = {}
    for name in index.shards:
        # A shard that cannot be reached is reported where it is opened; callers that need only labels never open one.
        # Resolved as resolve_within does for the reader, which drops a missing folder before "..". Before Python 3.13
        # resolving a link that points to itself raises RuntimeError.
        with contextlib.suppress(OSError, RuntimeError):
            first_name = names_by_file.setdefault(_file_identity((path.parent / name).resolve()), name)
            if first_name != name:
                raise ValueError(
                    f"Shard index {path} lists one file as both {first_name} and {name}, so a reader would yield its "
                    "samples twice; re-pack the split."
                )
    return index
