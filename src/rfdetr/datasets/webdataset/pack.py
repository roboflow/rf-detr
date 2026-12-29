# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Pack COCO-format datasets into deterministic WebDataset tar shards.

Purpose: Convert one COCO split into tar shards and its JSON index. Scope: standard-library archive writing, per-shard
sample seek points, deterministic generation names and atomic index publication. Usage: call pack_coco_to_shards or the
dedicated CLI. Outputs: tar shards and an index under the requested output directory. Failure: rejects malformed
annotations and paths before publishing a partial index. Used by: rfdetr.cli.webdataset and library callers.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path, PurePath
from typing import Any

from rfdetr.datasets.coco import _check_unique_ids
from rfdetr.datasets.webdataset.index import (
    DEFAULT_MAX_SHARD_BYTES,
    IMAGE_EXTENSIONS,
    SEEK_STRIDE,
    TAR_BLOCK_BYTES,
    CategoryIdPolicy,
    ShardIndex,
    WebDatasetSplitUnavailableError,
    _entries_without_null,
    _file_identity,
    _parse_category_id,
    _sample_key,
    _shard_name,
    _validate_split_name,
    index_name,
    read_shard_index,
    resolve_within,
)
from rfdetr.utilities.logger import get_logger

logger = get_logger()

_TAR_MEMBER_MODE = 0o644


def tar_member_bytes(payload_len: int) -> int:
    """Return the on-disk bytes occupied by a POSIX tar member payload.

    Each member adds one header block and rounds its content up to the next
    block. Packing uses this rather than raw payload lengths to respect the
    requested shard-size boundary.

    Args:
        payload_len: Content length of the member, in bytes.

    Returns:
        Total bytes occupied in the tar archive, including header and padding.

    Examples:
        >>> tar_member_bytes(0)
        512
        >>> tar_member_bytes(513)
        1536
    """
    return TAR_BLOCK_BYTES + -(-payload_len // TAR_BLOCK_BYTES) * TAR_BLOCK_BYTES


def _add_bytes(tar: tarfile.TarFile, name: str, payload: bytes) -> None:
    """Append *payload* to *tar* as a regular member named *name*.

    Ownership and timestamps are zeroed so that packing the same split twice produces byte-identical shards.

    Args:
        tar: Open archive to append to.
        name: Member name, whose extension becomes the sample's WebDataset field.
        payload: Member contents.
    """
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    info.mode = _TAR_MEMBER_MODE
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tar.addfile(info, io.BytesIO(payload))


def _annotations_by_image(coco_data: dict[str, Any]) -> dict[Any, list[dict[str, Any]]]:
    """Group a parsed COCO file's annotations by ``image_id``.

    Args:
        coco_data: Parsed COCO JSON.

    Returns:
        Mapping from image id to its annotation list; images without annotations are absent.

    Examples:
        >>> _annotations_by_image({"annotations": [{"image_id": 5, "category_id": 1}]})[5][0]["category_id"]
        1
    """
    grouped: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco_data.get("annotations", []):
        grouped[annotation["image_id"]].append(annotation)
    return grouped


def _shard_content_digest(path: Path) -> str:
    """Return a streamed SHA-256 hex digest of *path*'s bytes.

    Args:
        path: Shard file to digest.

    Returns:
        Full 64-character hex digest.
    """
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _pack_generation(payload: dict[str, Any], shard_digests: list[str]) -> str:
    """Derive a short generation token from what was packed.

    Deterministic on purpose: the same split packed twice produces the same token, so re-packing unchanged data
    reproduces the same file names rather than churning the directory. Any change to the sample count, the
    category set, the per-shard sample counts or a shard's actual bytes changes the token, which is what keeps
    a re-pack from writing over the shards a currently published index still references — including the case a
    byte size alone would miss: a changed image or annotation whose re-encoded shard happens to land on the same
    padded tar size as the one it replaces.

    Args:
        payload: The index mapping for this pack, excluding the shard names it is about to name.
        shard_digests: SHA-256 hex digest of each staged shard's content, in order (see
            :func:`_shard_content_digest`).

    Returns:
        Eight hex characters.

    Examples:
        >>> a = _pack_generation({"split": "train", "num_samples": 2}, ["aa", "bb"])
        >>> a == _pack_generation({"split": "train", "num_samples": 2}, ["aa", "bb"])
        True
        >>> a == _pack_generation({"split": "train", "num_samples": 2}, ["aa", "cc"])
        False
    """
    material = json.dumps({"index": payload, "digests": shard_digests}, sort_keys=True).encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:8]


def _published_shard_names(destination: Path, split: str) -> set[str]:
    """Return the shard names the currently published index of *split* references.

    Reading the index rather than globbing keeps cleanup scoped to what this split actually published: the
    directory legitimately holds other splits, and a half-written generation from a crashed run must not be
    mistaken for a live one.

    Args:
        destination: Directory holding the pack.
        split: Split whose published index to read.

    Returns:
        Shard file names from the published index, or an empty set when the split has no index yet or its index
        cannot be read. The unreadable case is logged as a warning, because the shards that index names are then
        not cleaned up.

    Examples:
        >>> _published_shard_names(Path("/nonexistent"), "train")
        set()
    """
    try:
        return set(read_shard_index(destination, split).shards)
    except WebDatasetSplitUnavailableError:
        return set()
    except (OSError, ValueError, KeyError) as error:
        logger.warning(
            "Cannot read the previous shard index %s (%s); any shards only it names are left on disk.",
            destination / index_name(split),
            error,
        )
        return set()


def _check_raw_ids(index: ShardIndex, annotations_path: Path) -> None:
    """Reject negative IDs before raw labels can index class names or logits from the end.

    Args:
        index: Index of the split about to be published.
        annotations_path: COCO annotation file, named in the error.

    Raises:
        ValueError: If an annotated category ID or a listed category ID is negative.
    """
    lowest_id: int | float = min(index.annotated_category_ids, default=0)
    for category in index.categories:
        # Other splits tolerate malformed records, including floats that class-name lookup converts to integers.
        with contextlib.suppress(KeyError, TypeError, ValueError):
            value = category["id"]
            lowest_id = min(lowest_id, value if isinstance(value, float) else _parse_category_id(value))
    if lowest_id < 0:
        raise ValueError(
            f"COCO annotation file {annotations_path} has negative category ID {lowest_id}. "
            'Use nonnegative IDs or set category_ids="remap" and re-pack the split.'
        )


def _check_train_labels(index: ShardIndex, labelled_ids: set[int], annotations_path: Path) -> None:
    """Refuse a train index that does not give every label a class of its own.

    Training reads its labels and class names from this index, so one that cannot give them never replaces a usable one.
    The other splits take their labels from the train index and may list an unused malformed category.

    Args:
        index: Train index about to be published.
        labelled_ids: Category ids of the annotations a reader turns into labels, so without crowd annotations.
        annotations_path: Source annotation file, named in the error.

    Raises:
        ValueError: If a category has no usable ``id`` and ``name``, if two categories share one integer id, or if a
            labelled category is not listed.

    Examples:
        >>> index = ShardIndex("train", (), 0, ({"id": 3, "name": "cat"},), (3, 9), "remap")
        >>> _check_train_labels(index, {3}, Path("train.json"))
        >>> _check_train_labels(index, {3, 9}, Path("train.json"))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: COCO annotation file train.json has annotations with category ids [9] that its categories ...
    """
    try:
        listed_ids = [_parse_category_id(category["id"]) for category in index.categories]
        index.class_names()
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as error:
        raise ValueError(
            f"COCO annotation file {annotations_path} has a category without a usable id and name ({error!r}); "
            "correct it and re-pack the split."
        ) from error
    # Class names use every category. A grouping entry can overwrite a name even if it is dropped from the mapping.
    _check_unique_ids(listed_ids, "categories", annotations_path)
    if unlisted_ids := sorted(labelled_ids.difference(listed_ids)):
        raise ValueError(
            f"COCO annotation file {annotations_path} has annotations with category ids {unlisted_ids} that its "
            "categories do not list; correct it and re-pack the split."
        )


def pack_coco_to_shards(
    image_dir: str | Path,
    annotations_file: str | Path,
    output_dir: str | Path,
    *,
    split: str = "train",
    max_shard_bytes: int = DEFAULT_MAX_SHARD_BYTES,
    category_ids: CategoryIdPolicy = "remap",
) -> ShardIndex:
    """Pack a COCO-format split into WebDataset tar shards plus a JSON index.

    Every image becomes two adjacent tar members sharing one basename: the original image file copied byte for byte,
    and a ``.json`` sidecar holding that image's ``image_id``, ``file_name`` and annotation list. A new shard is
    started once the current one reaches *max_shard_bytes*, so shards land near that size rather than exactly on it —
    a sample is never split across two shards. Size accounting counts each member's actual tar footprint (its
    512-byte header plus content padded to the next 512-byte boundary, see :func:`tar_member_bytes`), not just raw
    payload length, so shards land close to *max_shard_bytes* even with many small samples.

    The index also records a seek point every :data:`~rfdetr.datasets.webdataset.index.SEEK_STRIDE` samples of each
    shard, sample 0 included: the byte offset at which the archive writer emitted that sample's image member header.
    A reader can seek there and parse the shard mid-archive instead of reading every sample before it.

    Args:
        image_dir: Directory holding the split's image files, named as the annotation file's ``file_name`` entries.
        annotations_file: COCO-format JSON annotation file for the split.
        output_dir: Directory to write shards and the index into; created if absent.
        split: Split name used for the shard and index file names.
        max_shard_bytes: Size at which the current shard is closed and the next one opened.
        category_ids: ``"remap"`` assigns contiguous 0-based labels, matching
            :func:`~rfdetr.datasets.coco.build_roboflow_from_coco`. ``"raw"`` keeps the source ``category_id`` values
            as labels, matching :func:`~rfdetr.datasets.coco.build_coco`'s convention for evaluating a model trained
            on the COCO-2017 label space.

    Returns:
        The index describing what was written.

    Raises:
        FileNotFoundError: If *annotations_file* or a listed image file does not exist. A missing image is fatal
            rather than skipped: dropping training images silently is worse than failing on the file that is absent.
        ValueError: If *max_shard_bytes* is not positive, if the annotation file lists no images, if an image's
            ``file_name`` resolves outside *image_dir*, if an image has an extension the reader cannot decode, if
            ``categories`` is not a list or holds a null entry, if a category of the ``train`` split has no usable
            ``id`` and ``name``, shares its integer id with another one or is missing while annotations other than
            crowd regions use it, if an annotation's ``category_id`` is neither an integer nor an integer string,
            if ``"raw"`` mode encounters a negative ID in an annotation or category record, or if
            any annotation's ``image_id`` matches no image. A type mismatch between ``id`` and ``image_id`` would
            otherwise pack a split that silently drops or mislabels samples. Packing stops before publishing anything
            to *output_dir* on any of these failures, so
            a re-pack that fails partway through never leaves a previously-packed, valid split there in a corrupted,
            half-overwritten state.
    """
    if max_shard_bytes <= 0:
        raise ValueError(f"max_shard_bytes must be > 0, got {max_shard_bytes}.")
    if category_ids not in ("remap", "raw"):
        # The CLI constrains this with `choices`, but a library caller can pass anything. Without this the pack
        # succeeds and only fails later, at read time, when ShardIndex.from_json rejects the policy it wrote.
        raise ValueError(f"category_ids must be 'remap' or 'raw', got {category_ids!r}.")
    _validate_split_name(split)

    image_root = Path(image_dir)
    annotations_path = Path(annotations_file)
    if not annotations_path.exists():
        raise FileNotFoundError(f"COCO annotation file {annotations_path} does not exist.")

    with annotations_path.open(encoding="utf-8-sig") as handle:
        coco_data: dict[str, Any] = json.load(handle)

    images: list[dict[str, Any]] = list(coco_data.get("images", []))
    if not images:
        raise ValueError(f"COCO annotation file {annotations_path} lists no images; nothing to pack.")
    # The reader applies the same rule, so an index it would refuse never replaces a usable one.
    categories = _entries_without_null(coco_data, "categories", f"COCO annotation file {annotations_path}")

    grouped = _annotations_by_image(coco_data)
    image_ids = {image_entry["id"] for image_entry in images}
    orphaned_ids = sorted((set(grouped) - image_ids), key=str)
    if orphaned_ids:
        raise ValueError(
            f"{annotations_path} has {len(orphaned_ids)} annotation image_id value(s) matching no image "
            f"(e.g. {orphaned_ids[0]!r}): those annotations would be dropped silently. The usual cause is a type "
            "mismatch between images[].id and annotations[].image_id (one string, one int)."
        )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=f".{split}-pack-", dir=destination))

    shard_names: list[str] = []
    shard_sample_counts: list[int] = []
    shard_seek_offsets: list[list[int]] = []
    annotated_ids: set[int] = set()
    labelled_ids: set[int] = set()
    shard_index = 0
    written = 0
    shard_samples = 0
    tar: tarfile.TarFile | None = None
    shard_bytes = 0
    unpublished: list[Path] = []

    try:
        for position, image_entry in enumerate(images):
            file_name = str(image_entry["file_name"])
            candidate = PurePath(file_name)
            if candidate.anchor or ".." in candidate.parts:
                # Lexical check only, deliberately not `.resolve()` + `is_relative_to`: `.resolve()` follows
                # symlinks, and a legitimately symlinked image tree (the standard way a large COCO-scale split is
                # shared on a cluster without duplicating storage) would then resolve outside `image_root` and be
                # rejected even though `file_name` itself never leaves it. The actual threat is a crafted
                # `file_name` string, which is lexical by construction.
                raise ValueError(
                    f"Image file_name {file_name!r} in {annotations_path} is absolute or escapes {image_root} "
                    "via '..'; refusing to read a file the split's image directory does not own."
                )
            source = image_root / file_name
            if not source.exists():
                raise FileNotFoundError(
                    f"Image {source} listed in {annotations_path} does not exist; "
                    "packing stops rather than silently dropping it from the training set."
                )
            extension = source.suffix.lower().lstrip(".")
            if extension not in IMAGE_EXTENSIONS:
                raise ValueError(
                    f"Image {source} has extension {extension or '(none)'}, which the shard reader cannot decode "
                    f"(supported: {', '.join(IMAGE_EXTENSIONS)}). Convert the split before packing, so this fails "
                    "here rather than on the first training batch."
                )
            payload = source.read_bytes()
            annotations = grouped.get(image_entry["id"], [])
            for annotation in annotations:
                try:
                    category_id = _parse_category_id(annotation["category_id"])
                except (KeyError, ValueError) as error:
                    raise ValueError(
                        f"COCO annotation file {annotations_path} has a category_id that is not an integer "
                        f"for image_id {image_entry['id']!r} ({error}); correct it and re-pack the split."
                    ) from error
                # The reader uses the sidecar value directly as a label or as a key in its integer mapping.
                annotation["category_id"] = category_id
                annotated_ids.add(category_id)
                if annotation.get("iscrowd", 0) == 0:
                    labelled_ids.add(category_id)
            sidecar = json.dumps(
                {
                    "image_id": image_entry["id"],
                    "file_name": image_entry["file_name"],
                    "annotations": annotations,
                }
            ).encode("utf-8")

            if tar is None:
                name = _shard_name(split, shard_index)
                tar = tarfile.open(work_dir / name, "w")
                shard_names.append(name)
                shard_seek_offsets.append([])
                shard_bytes = 0
                shard_samples = 0

            key = _sample_key(position)
            if shard_samples % SEEK_STRIDE == 0:
                # The writer's own position, so the seek point is exactly where this sample's header bytes went.
                shard_seek_offsets[-1].append(tar.offset)
            _add_bytes(tar, f"{key}.{extension}", payload)
            _add_bytes(tar, f"{key}.json", sidecar)
            shard_bytes += tar_member_bytes(len(payload)) + tar_member_bytes(len(sidecar))
            written += 1
            shard_samples += 1

            if shard_bytes >= max_shard_bytes:
                tar.close()
                tar = None
                shard_sample_counts.append(shard_samples)
                shard_index += 1

        if tar is not None:
            tar.close()
            tar = None
            shard_sample_counts.append(shard_samples)

        provisional = list(shard_names)
        shard_digests = [_shard_content_digest(work_dir / name) for name in provisional]
        # Seek offsets are left out on purpose: they follow from the shard bytes the digests already cover, so the
        # same data keeps the same shard names it had before seek points were recorded.
        generation = _pack_generation(
            {
                "split": split,
                "num_samples": written,
                "categories": categories,
                "annotated_category_ids": sorted(annotated_ids),
                "category_ids": category_ids,
                "samples_per_shard": shard_sample_counts,
            },
            shard_digests,
        )
        shard_names = [_shard_name(split, position, generation) for position in range(len(provisional))]
        index = ShardIndex(
            split=split,
            shards=tuple(shard_names),
            num_samples=written,
            categories=tuple(categories),
            annotated_category_ids=tuple(sorted(annotated_ids)),
            category_ids=category_ids,
            samples_per_shard=tuple(shard_sample_counts),
            seek_stride=SEEK_STRIDE,
            seek_offsets=tuple(tuple(anchors) for anchors in shard_seek_offsets),
        )
        if category_ids == "raw":
            _check_raw_ids(index, annotations_path)
        if split == "train":
            _check_train_labels(index, labelled_ids, annotations_path)
        index_bytes = json.dumps(index.to_json()).encode("utf-8")

        # Every shard packed successfully: publish shards and the index together. A previous pack's shards that
        # this run does not reproduce (e.g. it produced fewer of them) are removed too, so no stale, unindexed
        # shard is left behind. The index is written last, so a reader can never observe an index whose shard
        # list is only partially on disk.
        # Shard names carry this run's generation token (content-derived, see _pack_generation), so moving them
        # in cannot overwrite a shard the published index still points at. Publication is therefore: move this
        # generation's shards in, swap the index with os.replace (atomic on POSIX), then drop the shards only
        # the previous index referenced. A reader that opened the old index keeps a complete pack until that
        # last step; one that opens the new index sees this generation in full.
        # This narrows, but does not close, the window where a concurrent reader loses files mid-epoch: a
        # reader that opened the old index and has not yet finished reading every shard it names can still hit
        # a missing file once the cleanup step below runs. Closing that fully needs reference-counted or
        # TTL-based garbage collection of old generations across active readers, which is a design decision
        # beyond what this module tracks today (no reader registry exists to know when it is safe to delete).
        previous = _published_shard_names(destination, split)
        for staged, published in zip(provisional, shard_names):
            target = destination / published
            # Names are content-derived, so a file already here is this same shard and may be one the published
            # index names, even an index too damaged to list it. Only a file this run creates is ever rolled back.
            existed = target.exists()
            (work_dir / staged).replace(target)
            if not existed:
                unpublished.append(target)
        # Staged inside work_dir, not destination: work_dir was created with dir=destination (same filesystem,
        # so the replace() below stays an atomic rename), and this way a failure between write_bytes and
        # replace() leaves the partial file inside work_dir, where the finally block's rmtree cleans it up
        # instead of leaving a stray dotfile behind in destination.
        staged_index = work_dir / f".{index_name(split)}.{generation}"
        staged_index.write_bytes(index_bytes)
        staged_index.replace(destination / index_name(split))
        # The index now owns these shards; a later stale-generation cleanup failure must not remove them.
        unpublished.clear()
        # Compared as files, not names: the previous index can spell a shard this run just published differently,
        # such as "./<name>", and unlinking that alias would delete the published shard.
        published_files = {_file_identity(destination / name) for name in shard_names}
        for name in previous - set(shard_names):
            stale = resolve_within(destination, name)
            with contextlib.suppress(FileNotFoundError):
                if _file_identity(stale) not in published_files:
                    stale.unlink()
    finally:
        # Roll back only files introduced by this attempt, never one that was on disk before it.
        if unpublished:
            logger.warning("Rolling back %d unpublished shard(s) for split %r.", len(unpublished), split)
        for path in unpublished:
            path.unlink(missing_ok=True)
        if tar is not None:
            tar.close()
        shutil.rmtree(work_dir, ignore_errors=True)

    logger.info("Packed %d %s samples into %d shard(s) at %s", written, split, len(shard_names), destination)
    return index
