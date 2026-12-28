# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for packed shard seek points and exact sample-range reads from real packed shards."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pytest_mock import MockerFixture

from rfdetr.datasets.webdataset._ranges import iter_shard_range
from rfdetr.datasets.webdataset.index import SEEK_STRIDE, ShardIndex, index_name, read_shard_index
from rfdetr.datasets.webdataset.pack import pack_coco_to_shards
from tests._markers import _requires_symlink_privilege, _requires_webdataset

#: Samples in the shared single-shard pack: seek points at 0, 64 and 128, then a partial stride.
_COUNT = 150


def _image_bytes(position: int) -> bytes:
    """Return sample *position*'s stand-in image; the packer copies image bytes without decoding them.

    Lengths vary between one and several tar blocks, so seek points do not fall on a regular byte grid.

    Examples:
        >>> _image_bytes(0), len(_image_bytes(1)), len(_image_bytes(2))
        (b'image-0000|', 418, 825)
    """
    return f"image-{position:04d}|".encode() * (1 + (position * 37) % 80)


def _pack_split(root: Path, count: int, max_shard_bytes: int = 100 * 1024 * 1024) -> tuple[Path, ShardIndex]:
    """Pack *count* stand-in samples under *root*; return the shard directory and the published index.

    Examples:
        >>> import tempfile
        >>> from unittest.mock import patch
        >>> with tempfile.TemporaryDirectory() as tmp, patch("rfdetr.datasets.webdataset.pack.logger.info"):
        ...     _, packed = _pack_split(Path(tmp), 3)
        >>> packed.samples_per_shard, packed.seek_stride, packed.seek_offsets
        ((3,), 64, ((0,),))
    """
    image_dir = root / "images"
    image_dir.mkdir(parents=True)
    images = []
    for position in range(count):
        (image_dir / f"img_{position:04d}.jpg").write_bytes(_image_bytes(position))
        images.append({"id": 1000 + position, "file_name": f"img_{position:04d}.jpg", "height": 4, "width": 4})
    annotations = root / "annotations.json"
    annotations.write_text(json.dumps({"images": images, "annotations": [], "categories": []}), encoding="utf-8")
    shard_dir = root / "shards"
    return shard_dir, pack_coco_to_shards(image_dir, annotations, shard_dir, max_shard_bytes=max_shard_bytes)


def _header_offset(shard: Path, member: str) -> int:
    """Return the byte offset of *member*'s tar header in *shard*, as the standard library parses it.

    Examples:
        >>> import io, tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     with tarfile.open(Path(tmp) / "s.tar", "w") as tar:
        ...         for name in ("a", "b"):
        ...             tar.addfile(tarfile.TarInfo(name), io.BytesIO())
        ...     _header_offset(Path(tmp) / "s.tar", "b")
        512
    """
    with tarfile.open(shard) as tar:
        return tar.getmember(member).offset


@pytest.fixture(scope="module")
def single_shard(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ShardIndex]:
    """One packed shard of :data:`_COUNT` samples, shared read-only by this module.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> shard, packed = single_shard  # doctest: +SKIP
    """
    shard_dir, packed = _pack_split(tmp_path_factory.mktemp("single"), _COUNT)
    return shard_dir / packed.shards[0], packed


def test_seek_points_are_image_header_offsets_in_every_shard(tmp_path: Path) -> None:
    """Every shard records the real header offset of its own sample 0, 64, 128, ...

    and the index round-trips.
    """
    shard_dir, packed = _pack_split(tmp_path, 400, max_shard_bytes=300 * 1024)
    assert len(packed.shards) > 1 and min(packed.samples_per_shard) > SEEK_STRIDE
    first_key = 0
    for name, count, anchors in zip(packed.shards, packed.samples_per_shard, packed.seek_offsets):
        ordinals = range(0, count, SEEK_STRIDE)
        assert list(anchors) == [_header_offset(shard_dir / name, f"{first_key + local:08d}.jpg") for local in ordinals]
        first_key += count
    assert read_shard_index(shard_dir, "train") == packed


def _valid_payload() -> dict[str, Any]:
    """Return a valid two-shard index payload with seek points, for the malformed cases to mutate.

    Examples:
        >>> ShardIndex.from_json(_valid_payload()).seek_point(0, 129)
        (128, 16384)
    """
    return {
        "version": 1,
        "split": "train",
        "shards": ["a.tar", "b.tar"],
        "num_samples": 135,
        "category_ids": "remap",
        "samples_per_shard": [130, 5],
        "seek_stride": 64,
        "seek_offsets": [[0, 8192, 16384], [0]],
    }


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"seek_stride": 0}, id="stride-zero"),
        # One seek point per sample is right for a stride of 1, which True equals, so only its type is wrong.
        pytest.param(
            {
                "num_samples": 3,
                "samples_per_shard": [2, 1],
                "seek_stride": True,
                "seek_offsets": [[0, 8192], [0]],
            },
            id="stride-bool",
        ),
        pytest.param({"seek_stride": None}, id="offsets-without-stride"),
        pytest.param({"seek_offsets": None}, id="stride-without-offsets"),
        pytest.param({"seek_offsets": [[0, 8192, 16384]]}, id="offsets-for-fewer-shards"),
        pytest.param({"seek_offsets": [[0, 8192], [0]]}, id="too-few-seek-points"),
        pytest.param({"seek_offsets": [[512, 8192, 16384], [0]]}, id="sample-zero-not-at-byte-zero"),
        pytest.param({"seek_offsets": [[0, 16384, 8192], [0]]}, id="not-increasing"),
        pytest.param({"seek_offsets": [[0, 8000, 16384], [0]]}, id="off-block-boundary"),
        pytest.param({"seek_offsets": [[0, 8192.0, 16384], [0]]}, id="non-integer"),
        pytest.param({"samples_per_shard": None}, id="seek-points-without-counts"),
        pytest.param({"samples_per_shard": [135]}, id="counts-for-fewer-shards"),
        # Without seek points, which an empty shard cannot have, only the count itself is wrong.
        pytest.param({"samples_per_shard": [135, 0], "seek_stride": None, "seek_offsets": None}, id="empty-shard"),
        pytest.param({"samples_per_shard": [130, 6]}, id="counts-disagree-with-total"),
        pytest.param({"samples_per_shard": [130.5, 5]}, id="fractional-count"),
        pytest.param({"samples_per_shard": [134, True]}, id="bool-count"),
        pytest.param({"samples_per_shard": [130, None]}, id="null-count"),
        pytest.param({"samples_per_shard": "130,5"}, id="counts-not-a-list"),
    ],
)
def test_malformed_index_metadata_is_rejected(changes: dict[str, Any]) -> None:
    """Counts and seek points that could misdirect a reader fail when the index is read; ``None`` drops the key."""
    payload = _valid_payload()
    for key, value in changes.items():
        if value is None:
            del payload[key]
        else:
            payload[key] = value
    with pytest.raises(ValueError, match="re-pack the split"):
        ShardIndex.from_json(payload)


def test_null_sample_counts_are_rejected() -> None:
    """A ``samples_per_shard`` of JSON ``null`` raises ValueError, not the TypeError of iterating ``None``."""
    payload = _valid_payload()
    payload["samples_per_shard"] = None
    with pytest.raises(ValueError, match="re-pack the split"):
        ShardIndex.from_json(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("version", None, id="null-version"),
        pytest.param("version", "1", id="string-version"),
        pytest.param("num_samples", None, id="null-total"),
        pytest.param("num_samples", True, id="bool-total"),
        pytest.param("num_samples", -1, id="negative-total"),
        pytest.param("shards", None, id="null-shards"),
        pytest.param("shards", "x.tar", id="string-shards"),
        pytest.param("shards", ["a.tar", 2], id="non-string-shard"),
        pytest.param("categories", None, id="null-categories"),
        pytest.param("categories", [{"id": 1, "name": "cat"}, None], id="null-category"),
        pytest.param("categories", "12", id="string-categories"),
        pytest.param("categories", {"id": 1, "name": "cat"}, id="mapping-categories"),
        pytest.param("annotated_category_ids", None, id="null-annotated-ids"),
        pytest.param("annotated_category_ids", [1, None], id="null-annotated-id"),
        # Iterating either would yield usable-looking ids: 1 and 2 from the string, 1 from the mapping's key.
        pytest.param("annotated_category_ids", "12", id="string-annotated-ids"),
        pytest.param("annotated_category_ids", {"1": "cat"}, id="mapping-annotated-ids"),
        pytest.param("annotated_category_ids", [{}], id="mapping-annotated-id"),
        pytest.param("annotated_category_ids", [[]], id="list-annotated-id"),
        pytest.param("annotated_category_ids", [1.5], id="fractional-annotated-id"),
        pytest.param("annotated_category_ids", [True], id="boolean-annotated-id"),
        # What json reads back from Infinity.
        pytest.param("annotated_category_ids", [float("inf")], id="infinite-annotated-id"),
    ],
)
def test_null_or_mistyped_index_field_is_rejected(field: str, value: Any) -> None:
    """A null or mistyped version, total or list field raises ValueError naming a re-pack, never a TypeError."""
    # Omit optional counts and seek points so a mismatch cannot mask an invalid field.
    payload = {"version": 1, "split": "train", "shards": ["a.tar"], "num_samples": 1}
    payload[field] = value
    with pytest.raises(ValueError, match="re-pack the"):
        ShardIndex.from_json(payload)


@pytest.mark.parametrize(
    ("shards", "repeated"),
    [
        pytest.param(["a.tar", "a.tar"], "a.tar", id="single-duplicate"),
        pytest.param(["a.tar", "b.tar", "b.tar", "a.tar"], "b.tar", id="first-repeat-in-packing-order"),
    ],
)
def test_shard_listed_twice_is_rejected(shards: list[str], repeated: str) -> None:
    """The error names the first shard encountered twice, even if another shard repeats later."""
    payload = {"version": 1, "split": "train", "shards": shards, "num_samples": len(shards)}
    with pytest.raises(ValueError) as error:
        ShardIndex.from_json(payload)
    assert f"lists {repeated} more than once" in str(error.value)


def _write_index(shard_dir: Path, shards: list[str]) -> None:
    """Write a ``train`` index listing *shards*, one sample each, into *shard_dir*.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _write_index(Path(tmp), ["a.tar"])
        ...     read_shard_index(tmp, "train").shards
        ('a.tar',)
    """
    payload = {"version": 1, "split": "train", "shards": shards, "num_samples": len(shards)}
    (shard_dir / index_name("train")).write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("alias", ["./a.tar", "sub/../a.tar", "missing/../a.tar", "../shards/a.tar", "A.TAR"])
def test_one_shard_listed_under_two_names_is_rejected(tmp_path: Path, alias: str) -> None:
    """Two entries that reach one file are refused, because a reader would yield its samples twice."""
    shard_dir = tmp_path / "shards"
    (shard_dir / "sub").mkdir(parents=True)
    (shard_dir / "a.tar").write_bytes(b"shard")
    if alias == "A.TAR" and not (shard_dir / alias).exists():
        # Where file names are case-sensitive, A.TAR reaches the same file only through a second hard link.
        os.link(shard_dir / "a.tar", shard_dir / alias)
    _write_index(shard_dir, ["a.tar", alias])

    with pytest.raises(ValueError) as error:
        read_shard_index(shard_dir, "train")

    assert f"lists one file as both a.tar and {alias}" in str(error.value)


def test_same_name_outside_split_directory_is_not_an_alias(tmp_path: Path) -> None:
    """An entry leaving the split directory stays distinct from a shard of the same name inside it.

    The index still loads, so opening or deleting that entry is what refuses it, by name.
    """
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    for folder in (tmp_path, shard_dir):
        (folder / "a.tar").write_bytes(b"shard")
    _write_index(shard_dir, ["a.tar", "../a.tar"])

    assert read_shard_index(shard_dir, "train").shards == ("a.tar", "../a.tar")


@_requires_symlink_privilege
def test_parent_of_a_linked_directory_is_not_collapsed_as_text(tmp_path: Path) -> None:
    """``link/../a.tar`` is another file than ``a.tar`` when the link points into a deeper directory."""
    (tmp_path / "deep" / "inner").mkdir(parents=True)
    (tmp_path / "link").symlink_to(tmp_path / "deep" / "inner", target_is_directory=True)
    for folder in (tmp_path, tmp_path / "deep"):
        (folder / "a.tar").write_bytes(b"shard")
    _write_index(tmp_path, ["a.tar", "link/../a.tar"])

    assert read_shard_index(tmp_path, "train").shards == ("a.tar", "link/../a.tar")


def test_index_without_seek_points_reads_from_shard_start(
    single_shard: tuple[Path, ShardIndex], tmp_path: Path
) -> None:
    """An index published before seek points existed still loads and directs every read to the shard's first byte."""
    shard, packed = single_shard
    payload = json.loads((shard.parent / index_name("train")).read_text(encoding="utf-8"))
    del payload["seek_stride"], payload["seek_offsets"]
    (tmp_path / index_name("train")).write_text(json.dumps(payload), encoding="utf-8")
    legacy = read_shard_index(tmp_path, "train")
    assert legacy.samples_per_shard == packed.samples_per_shard
    assert legacy.seek_point(0, 140) == (0, 0)


@_requires_webdataset
@pytest.mark.parametrize("from_shard_start", [False, True])
@pytest.mark.parametrize(("start", "stop"), [(0, _COUNT), (60, 70), (64, 65), (100, 140), (127, 129), (149, 150)])
def test_range_matches_packed_samples(
    single_shard: tuple[Path, ShardIndex], start: int, stop: int, from_shard_start: bool
) -> None:
    """Keys, image bytes and sidecars match the source, read across seek points or from the shard start."""
    shard, packed = single_shard
    seek_point = (0, 0) if from_shard_start else packed.seek_point(0, start)
    samples = list(iter_shard_range(shard, "file:shard.tar", start, stop, seek_point, first_position=0))
    assert [sample["__key__"] for sample in samples] == [f"{position:08d}" for position in range(start, stop)]
    for position, sample in zip(range(start, stop), samples):
        assert sample["__url__"] == "file:shard.tar"
        assert sample["jpg"] == _image_bytes(position)
        assert json.loads(sample["json"])["image_id"] == 1000 + position


@_requires_webdataset
def test_seek_point_on_another_sample_raises(single_shard: tuple[Path, ShardIndex]) -> None:
    """A block-aligned seek point on sample 64's header, recorded as sample 70, raises instead of shifting the range."""
    shard, _ = single_shard
    seek_point = (70, _header_offset(shard, f"{64:08d}.jpg"))
    with pytest.raises(tarfile.ReadError, match="holds sample '00000064', not '00000070'"):
        list(iter_shard_range(shard, "url", 74, 80, seek_point, first_position=0))


def _copy_without_sample(shard: Path, target: Path, key: str) -> None:
    """Copy tar *shard* to *target* without the members of sample *key*, leaving every other member in order.

    Examples:
        >>> import io, tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     with tarfile.open(Path(tmp) / "s.tar", "w") as tar:
        ...         for name in ("0.jpg", "0.json", "1.jpg", "1.json"):
        ...             tar.addfile(tarfile.TarInfo(name), io.BytesIO())
        ...     _copy_without_sample(Path(tmp) / "s.tar", Path(tmp) / "t.tar", "0")
        ...     tarfile.open(Path(tmp) / "t.tar").getnames()
        ['1.jpg', '1.json']
    """
    with tarfile.open(shard) as source, tarfile.open(target, "w") as copy:
        for member in source.getmembers():
            if member.name.split(".")[0] != key:
                copy.addfile(member, source.extractfile(member))


@pytest.fixture(scope="module")
def multi_shard(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, ShardIndex]:
    """A split packed into several shards, each holding more than one seek stride, shared read-only by this module.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> shard_dir, packed = multi_shard  # doctest: +SKIP
    """
    shard_dir, packed = _pack_split(tmp_path_factory.mktemp("multi"), 400, max_shard_bytes=300 * 1024)
    assert len(packed.shards) > 2 and min(packed.samples_per_shard) > SEEK_STRIDE
    return shard_dir, packed


@_requires_webdataset
def test_range_reads_reuse_shard_positions(multi_shard: tuple[Path, ShardIndex], mocker: MockerFixture) -> None:
    """Nonzero seeks in later shards use cached split positions without scanning earlier counts."""
    from rfdetr.datasets.webdataset.load import WebDatasetDetection

    shard_dir, packed = multi_shard
    dataset = WebDatasetDetection(shard_dir, "train", transforms=None)
    start = SEEK_STRIDE + 3
    assert packed.seek_point(2, start)[1] > 0
    assert packed.seek_point(1, start)[1] > 0
    counts = mocker.MagicMock(spec=tuple)
    counts.__getitem__.side_effect = packed.samples_per_shard.__getitem__
    counts.__iter__.return_value = packed.samples_per_shard
    dataset.index = replace(packed, samples_per_shard=counts)

    samples = list(dataset._read_ranges(iter([(2, start, start + 1), (1, start, start + 1)])))

    assert [sample["__key__"] for sample in samples] == [
        f"{sum(packed.samples_per_shard[:2]) + start:08d}",
        f"{packed.samples_per_shard[0] + start:08d}",
    ]
    counts.__getitem__.assert_not_called()
    counts.__iter__.assert_not_called()


@_requires_webdataset
@pytest.mark.parametrize("shard", [1, 2])
@pytest.mark.parametrize("past_seek_point", [False, True])
def test_dataset_reads_later_shard_by_split_position(
    multi_shard: tuple[Path, ShardIndex], shard: int, past_seek_point: bool
) -> None:
    """A range of shard 1 or 2 yields the samples at the split positions after the earlier shards, not shard 0's."""
    from rfdetr.datasets.webdataset.load import WebDatasetDetection

    shard_dir, packed = multi_shard
    start = SEEK_STRIDE + 3 if past_seek_point else 3
    first_position = sum(packed.samples_per_shard[:shard])
    dataset = WebDatasetDetection(shard_dir, "train", transforms=None)
    samples = list(dataset._read_ranges(iter([(shard, start, start + 5)])))
    positions = range(first_position + start, first_position + start + 5)
    assert [sample["__key__"] for sample in samples] == [f"{position:08d}" for position in positions]
    assert [sample["jpg"] for sample in samples] == [_image_bytes(position) for position in positions]


@_requires_webdataset
def test_dataset_read_across_missing_sample_raises(single_shard: tuple[Path, ShardIndex], tmp_path: Path) -> None:
    """A shard missing sample 10 raises on a range spanning it, instead of shifting sample 20 into the range."""
    from rfdetr.datasets.webdataset.load import WebDatasetDetection

    shard, _ = single_shard
    shutil.copyfile(shard.parent / index_name("train"), tmp_path / index_name("train"))
    _copy_without_sample(shard, tmp_path / shard.name, f"{10:08d}")
    dataset = WebDatasetDetection(tmp_path, "train", transforms=None)
    with pytest.raises(tarfile.ReadError, match="holds sample '00000011', not '00000010'"):
        list(dataset._read_ranges(iter([(0, 0, 20)])))


@_requires_webdataset
@pytest.mark.parametrize("cut_inside_payload", [False, True])
def test_truncation_before_range_end_raises(
    single_shard: tuple[Path, ShardIndex], tmp_path: Path, cut_inside_payload: bool
) -> None:
    """A shard cut before the requested range ends raises instead of yielding a shorter range."""
    shard, packed = single_shard
    truncated = tmp_path / shard.name
    shutil.copyfile(shard, truncated)
    with truncated.open("r+b") as handle:
        handle.truncate(_header_offset(shard, f"{100:08d}.jpg") + (520 if cut_inside_payload else 0))
    with pytest.raises(tarfile.ReadError):
        list(iter_shard_range(truncated, "url", 110, 120, packed.seek_point(0, 110)))


@_requires_webdataset
@pytest.mark.parametrize("consumed", [1, None])
def test_shard_file_is_closed_after_use(
    single_shard: tuple[Path, ShardIndex], monkeypatch: pytest.MonkeyPatch, consumed: int | None
) -> None:
    """The shard handle is released whether the range is read to the end or abandoned part-way."""
    shard, packed = single_shard
    handles: list[Any] = []

    def recording_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        """Open *self* with the real ``Path.open``, record the handle in ``handles`` and return it.

        Examples:
            A closure over the enclosing test's ``handles`` and ``real_open``, so the example is skipped.

            >>> recording_open(Path("shard.tar"), "rb")  # doctest: +SKIP
        """
        handles.append(real_open(self, *args, **kwargs))
        return handles[-1]

    real_open = Path.open
    monkeypatch.setattr(Path, "open", recording_open)
    samples = iter_shard_range(shard, "url", 60, 70, packed.seek_point(0, 60))
    if consumed is None:
        assert len(list(samples)) == 10
    else:
        next(samples)
        samples.close()  # type: ignore[attr-defined]
    assert len(handles) == 1 and handles[0].closed


@_requires_webdataset
def test_worker_beyond_configured_count_is_refused(
    single_shard: tuple[Path, ShardIndex], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker the epoch was not configured for raises an error naming both worker counts."""
    from types import SimpleNamespace

    import torch.utils.data

    from rfdetr.datasets.webdataset.load import WebDatasetDetection

    shard, _ = single_shard
    dataset = WebDatasetDetection(shard.parent, "train", transforms=None)
    dataset.configure_epoch(samples_per_worker=4, num_workers=1)
    second_of_two_workers = SimpleNamespace(id=1, num_workers=2, seed=1)
    monkeypatch.setattr(torch.utils.data, "get_worker_info", lambda: second_of_two_workers)

    with pytest.raises(ValueError, match=r"configured for 1 worker\(s\), but the DataLoader has 2"):
        list(dataset)
