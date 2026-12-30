# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Load WebDataset shards into RF-DETR streaming datasets and loaders.

Purpose: Read indexed tar shards with RF-DETR transforms and deterministic distributed worker planning. Scope: the
optional WebDataset dependency, iterable dataset, epoch sizing and DataLoader construction. Usage: build a dataset with
build_webdataset and a loader with build_webdataset_loader. Outputs: RF-DETR-compatible dataset samples and DataLoaders.
Failure: rejects missing indexes, incompatible distribution plans and unsupported keypoints. Used by: datasets, detr and
training module data.
"""

from __future__ import annotations

import json
import random
import re
import tarfile
from collections.abc import Callable, Iterator
from copy import copy
from functools import partial
from itertools import accumulate
from math import gcd
from pathlib import Path, PurePath
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.utils.data
from torch.utils.data import DataLoader

from rfdetr.config import MultiScale
from rfdetr.datasets._pillow_worker import image_mode
from rfdetr.datasets.coco import (
    ConvertCoco,
    CrowdRegion,
    _warn_on_category_name_mismatch,
    crowd_regions_from_coco,
    draft_size_for_transforms,
    make_coco_transforms,
    make_coco_transforms_square_div_64,
    scale_coco_annotation,
)
from rfdetr.datasets.io_utils import _warn_if_labels_follow_stored_pixels, decode_pil_image_bytes
from rfdetr.datasets.kornia_transforms import is_gpu_postprocess, resolve_backend_for_build
from rfdetr.datasets.webdataset._epoch import plan_worker_samples, worker_shard_ranges
from rfdetr.datasets.webdataset._ranges import iter_shard_range
from rfdetr.datasets.webdataset.index import (
    IMAGE_EXTENSIONS,
    WebDatasetSplitUnavailableError,
    category_names_by_label,
    read_shard_index,
    resolve_within,
)
from rfdetr.utilities.logger import get_logger

logger = get_logger()

#: Samples held in the training reservoir shuffle buffer, on top of shard-order shuffling.
DEFAULT_SHUFFLE_BUFFER = 1000

#: Report an evaluation imbalance, legacy shard imbalance or training remainder above this fraction.
SHARD_SKEW_WARN_FRACTION = 0.05

#: Reject a whole-shard training assignment more uneven than this when the index does not record sample counts.
SHARD_SKEW_RAISE_FRACTION = 0.30

#: Shards held in the training shard-order shuffle buffer.
DEFAULT_SHARD_SHUFFLE = 100


def _require_webdataset() -> Any:
    """Import and return the WebDataset module, or raise an actionable ImportError."""
    try:
        import webdataset
    except ImportError as exc:  # pragma: no cover - exercised only without the optional extra
        raise ImportError(
            "Streaming WebDataset shards requires the webdataset package. Install with: pip install 'rfdetr[data]'"
        ) from exc
    return webdataset


def _distributed_world_size() -> int:
    """Return the distributed world size, or ``1`` outside an initialised process group."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_world_size())
    return 1


def _distributed_rank() -> int:
    """Return the distributed rank, or ``0`` outside an initialised process group."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return int(torch.distributed.get_rank())
    return 0


def _fixed_node_splitter(rank: int, world_size: int) -> Callable[[Iterator[Any]], Iterator[Any]]:
    """Return a ``webdataset`` ``nodesplitter`` fixed to *rank* and *world_size* at closure-creation time.

    ``webdataset.split_by_node`` re-resolves rank and world size inside whichever process calls it, preferring
    the ``RANK``/``WORLD_SIZE`` environment variables and falling back to ``torch.distributed`` only when those
    are unset. Under a ``spawn``-started DataLoader worker (a fresh interpreter, distributed not yet initialised
    in the child) combined with a launcher that exports neither variable, that resolution can silently disagree
    with the world size this module's own epoch planning already used in the main process — every rank then
    streams the entire split, duplicated, with no error. Capturing the value the loader already resolved and
    applying it with a plain positional stride removes that second, independently-resolved source of truth.

    Args:
        rank: This process's rank, resolved once when the loader is built.
        world_size: Total ranks sharing the split, resolved once when the loader is built.

    Returns:
        A splitter usable as ``webdataset.WebDataset(..., nodesplitter=...)``.
    """

    def _split(source: Iterator[Any]) -> Iterator[Any]:
        if world_size > 1:
            for index, item in enumerate(source):
                if index % world_size == rank:
                    yield item
        else:
            yield from source

    return _split


def _shard_url(path: PurePath) -> str:
    """Name a local shard in WebDataset sample metadata and decoder diagnostics.

    Keep the existing forward-slash spelling, including on Windows. This is a display name, not a path to
    recover with a URL parser: for example, a literal ``#`` in the directory name would start a fragment.

    Args:
        path: Path to one shard, absolute or relative to the working directory.

    Returns:
        The ``__url__`` value for samples from this shard.

    Examples:
        >>> from pathlib import PurePosixPath, PureWindowsPath
        >>> _shard_url(PureWindowsPath(r"C:\\data\\shards\\train-000000.tar"))
        'file:C:/data/shards/train-000000.tar'
        >>> _shard_url(PurePosixPath("/data/shards/train-000000.tar"))
        'file:/data/shards/train-000000.tar'
    """
    return f"file:{path.as_posix()}"


def _open_local_shards(paths: Iterator[Path]) -> Iterator[dict[str, Any]]:
    """Open each assigned shard as a file rather than parsing its name as a URL.

    Args:
        paths: Validated local paths after rank and worker partitioning.

    Yields:
        An open shard for WebDataset's tar expander, with its original name for diagnostics.
    """
    for path in paths:
        with path.open("rb") as stream:
            yield {"url": _shard_url(path), "stream": stream, "local_path": str(path)}


class WebDatasetDetection(torch.utils.data.IterableDataset[tuple[Any, Any]]):
    """Streaming COCO-style detection dataset reading WebDataset tar shards.

    Yields the same ``(image, target)`` pairs as :class:`~rfdetr.datasets.coco.CocoDetection`: the sidecar JSON goes
    through :class:`~rfdetr.datasets.coco.ConvertCoco` and the result through *transforms*, both inside the DataLoader
    worker that read the shard.

    The loader chooses between two epoch modes:

    - **Unplanned** (the default, and what evaluation uses): every worker drains its own shards exactly once, so the
      split is seen once per epoch with no sample repeated or dropped. The dataset is unsized — ``len()`` raises
      :class:`TypeError`, as it does for any un-lengthed iterable — because the per-worker batch tails make the batch
      count depend on how shards happen to divide across workers.
    - **Planned** (training): each worker reads a disjoint sample range of the packed split. Each rank gets the
      same number of full accumulation windows, so ``len()`` gives the LR scheduler the exact epoch length.
      Old indexes without per-shard sample counts use whole shards and can repeat samples to fill a worker's quota.

    Args:
        shard_dir: Directory holding the shards and the split's index file.
        split: Split name to read.
        transforms: Transform pipeline applied to ``(image, target)`` after annotation conversion, or ``None``.
        include_masks: Decode polygon/RLE segmentation into binary mask tensors.
        cat2label: ``category_id`` to label-index mapping. ``None`` uses the mapping implied by the shard index.
        shuffle_buffer: Number of encoded samples to buffer for shuffling inside a worker; ``0`` disables it.
        shard_shuffle: A positive value shuffles the shards before training ranges are assigned. For whole-shard
            iteration it also sets WebDataset's shard shuffle buffer. ``0`` keeps packing order.
        seed: Rank-independent base seed for shard order. The loader uses a dedicated generator so rank-local
            random draws cannot change the pre-split permutation; see :meth:`_epoch_seeds`.
        draft_size: Smallest source extent the transform pipeline can consume without upscaling, applied by
            :func:`~rfdetr.datasets.io_utils.decode_pil_image_bytes` the same way the loose-file loaders apply it, or
            ``None`` to decode at full resolution. See :func:`~rfdetr.datasets.coco.draft_size_for_transforms`
            for when a non-``None`` value is actually correct — only the train split, never a mask dataset.
        num_channels: Input channel count of the model the dataset feeds (``ModelConfig.num_channels``).  ``3`` (the
            default) loads RGB, ``1`` grayscale and ``4`` RGBA, for which every image must store a fourth channel.
    """

    def __init__(
        self,
        shard_dir: str | Path,
        split: str,
        transforms: Any | None,
        *,
        include_masks: bool = False,
        cat2label: dict[int, int] | None = None,
        shuffle_buffer: int = 0,
        shard_shuffle: int = 0,
        seed: int = 0,
        draft_size: int | None = None,
        num_channels: int = 3,
    ) -> None:
        super().__init__()
        image_mode(num_channels)  # refuse a channel count image files cannot supply before reading the index
        self._num_channels = num_channels
        self._shard_dir = Path(shard_dir)
        self._split = split
        self._transforms = transforms
        self._shuffle_buffer = shuffle_buffer
        self._shard_shuffle = shard_shuffle
        self._seed = seed
        self._draft_size = draft_size
        # Set once a sample's boxes fit its quarter-turned photo only as stored; later samples are then not checked.
        self._warned_stored_frame_labels = False
        self.index = read_shard_index(self._shard_dir, split)
        self._shard_starts = tuple(accumulate(self.index.samples_per_shard, initial=0))
        self._label_categories = self.index.categories
        self.cat2label = self.index.cat2label() if cat2label is None else dict(cat2label)
        self.label2cat = None if self.cat2label is None else {label: cat_id for cat_id, label in self.cat2label.items()}
        self.prepare = ConvertCoco(include_masks=include_masks, cat2label=self.cat2label)
        self._worker_samples: tuple[int, ...] | None = None
        # Set by build_webdataset_loader: True once a training loader reads this dataset, False for evaluation.
        self._loader_fixed_epoch: bool | None = None
        # The dataset a loader's copy was made from, or None on that dataset itself; see _source.
        self._copied_from: WebDatasetDetection | None = None
        self._rank: int | None = None
        self._world_size: int | None = None
        # Epochs iterated in this process, by (rank, world_size), so ranks sharing a dataset do not count for each other
        # and a rank-zero preview with world size one leaves the distributed plan at its first epoch.
        self._epochs_started: dict[tuple[int | None, int | None], int] = {}
        # Loader generators by (rank, world_size). Starting an epoch draws the workers' seed from one in this process.
        self._loader_generators: dict[tuple[int, int], torch.Generator] = {}

    @property
    def total_samples(self) -> int:
        """Samples the shard index reports for this split, independent of any epoch plan."""
        return self.index.num_samples

    @property
    def class_names(self) -> list[str]:
        """Category names in label order, using train metadata when built for evaluation.

        The map-style datasets expose the same thing through their ``coco`` object, which a shard stream has no
        equivalent of; the packed index carries the category list instead. The layout — one entry per emitted
        label, ``"remap"`` versus ``"raw"`` — is :func:`~rfdetr.datasets.webdataset.index.category_names_by_label`,
        applied to whichever category list and mapping this dataset was built with (its own index's, or the train
        split's when built for evaluation), so an explicit ``cat2label`` is honoured here too.

        Returns:
            The category names, indexed by label, with an empty string at every label with no category.
        """
        return category_names_by_label(self._label_categories, self.cat2label)

    def crowd_regions(self, *, rank_local: bool = False) -> dict[int, list[CrowdRegion]]:
        """Read the split's crowd annotations (``iscrowd=1``) from the sidecars, for evaluation metrics.

        ``ConvertCoco`` drops them from the targets.

        Args:
            rank_local: Read only the assigned shards of an active, unshuffled evaluation stream when possible.
                Scan the whole split when the assignment is unknown.

        Returns:
            Crowd regions per image id in this dataset's label space, as
            :func:`~rfdetr.datasets.coco.crowd_regions_from_coco` returns them for loose files. Polygons stay
            uncompressed, because a sidecar does not record the image size.
        """
        paths = iter(self._shard_paths())
        if (
            rank_local
            and self._loader_fixed_epoch is False
            and self._rank is not None
            and self._world_size is not None
            and self._shard_shuffle == 0
        ):
            paths = _fixed_node_splitter(self._rank, self._world_size)(paths)

        crowds: list[dict[str, Any]] = []
        for path in paths:
            # Seek past images in ordinary tar files. Match WebDataset's compression detection, metadata exclusion,
            # and first-dot, case-insensitive sample suffix without loading the image members.
            with tarfile.open(path, "r:*") as shard:
                for member in shard:
                    if (
                        not member.isfile()
                        or re.match(r"__[^/]*__(?:$|/)", member.name)
                        or not re.fullmatch(r"(?:.*/|)[^.]+[.]json", member.name, flags=re.IGNORECASE)
                    ):
                        continue
                    sidecar = shard.extractfile(member)
                    if sidecar is not None:
                        with sidecar:
                            crowds.extend(entry for entry in json.load(sidecar)["annotations"] if entry.get("iscrowd"))
        return crowd_regions_from_coco(SimpleNamespace(anns=dict(enumerate(crowds)), cat2label=self.cat2label))

    def configure_epoch(self, *, samples_per_worker: int, num_workers: int) -> None:
        """Set an explicit equal sample quota for each worker.

        The training loader assigns quotas in whole batches.

        Args:
            samples_per_worker: Samples each DataLoader worker yields per epoch.
            num_workers: Number of iterating processes; use ``1`` for main-process iteration.

        Raises:
            ValueError: If either argument is below one.
        """
        if samples_per_worker < 1:
            raise ValueError(f"samples_per_worker must be >= 1, got {samples_per_worker}.")
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}.")
        self._worker_samples = (samples_per_worker,) * num_workers

    def configure_distribution(self, *, rank: int, world_size: int) -> None:
        """Record the rank and world size before the DataLoader starts worker processes.

        Workers use the parent's rank for both sample ranges and whole-shard evaluation, even when spawned
        workers do not have an initialized process group of their own.

        Args:
            rank: This process's rank.
            world_size: Total ranks sharing the split.
        """
        self._rank = rank
        self._world_size = world_size

    def __getstate__(self) -> dict[str, Any]:
        """Capture independent dataset state for a copy or pickle.

        A rebuilt RF-DETR loader uses the stored generators. Persistent workers keep their epoch counters in their own
        processes, and directly constructed DataLoaders supply their own generators.
        """
        source = self._source
        # Torch multiprocessing transports generator state tensors through shared storage. Bytes keep worker startup
        # independent of that transport while still preserving the precise state for a rebuilt loader.
        return {
            **self.__dict__,
            "_copied_from": None,
            "_epochs_started": source._epochs_started,
            "_loader_generators": {
                plan: generator.get_state().numpy().tobytes() for plan, generator in source._loader_generators.items()
            },
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore dataset state with independent loader generators."""
        self.__dict__.update(state)
        self._loader_generators = {
            plan: torch.Generator().set_state(torch.frombuffer(bytearray(generator_state), dtype=torch.uint8))
            if isinstance(generator_state, bytes)
            else generator_state
            for plan, generator_state in state.get("_loader_generators", {}).items()
        }

    @property
    def _source(self) -> WebDatasetDetection:
        """The dataset that records what every loader copy has read; a dataset that is no loader's copy is its own."""
        return self if self._copied_from is None else self._copied_from

    def _detach_stream(self) -> WebDatasetDetection:
        """Return the copy of this dataset one loader streams, with the plan recorded so far.

        A later loader on this dataset records its own quotas, rank and world size here, which must not reach a loader
        already built. What the copy reads is counted on this dataset, so a rebuilt loader continues the epochs streamed
        so far, whichever loader streamed them.
        """
        stream = copy(self)
        stream._copied_from = self
        return stream

    def __len__(self) -> int:
        """Return the planned per-epoch sample count for this rank.

        Raises:
            TypeError: If no epoch was planned, matching how ``len()`` behaves on any un-lengthed iterable.
        """
        if self._worker_samples is None:
            raise TypeError(
                f"WebDatasetDetection({self._split!r}) has no planned epoch length. "
                "Build a training loader or call configure_epoch() first, or treat the dataset as unsized."
            )
        return sum(self._worker_samples)

    def _epoch_seeds(self) -> tuple[int, int]:
        """Return this epoch's ``(shard_order_seed, buffer_seed)``.

        The loader's dedicated generator starts identically on every rank. Restarted workers receive its next
        base seed; persistent workers retain their original WorkerInfo seed and advance a local epoch counter.
        Removing the worker ID from that immutable seed recovers the same pre-split permutation on all ranks.
        The initialization hook changes torch's current seed for rank-specific augmentation and buffer randomness
        without changing WorkerInfo. Main-process iteration instead advances the dataset's own base seed.

        All ranks must iterate the same epochs with the same worker configuration. Direct DataLoader users must
        likewise supply synchronized generators; build_webdataset_loader establishes this contract automatically.

        Returns:
            Seed shared by every worker this epoch, and a seed unique to this worker.
        """
        source = self._source
        plan = (self._rank, self._world_size)
        epoch = source._epochs_started.get(plan, 0)
        # Replaced rather than updated in place: a copy() of the dataset, such as the one grids read, counts on its own.
        source._epochs_started = {**source._epochs_started, plan: epoch + 1}
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            shared = (self._seed + epoch) % (2**31)
            return shared, shared
        # WorkerInfo retains the loader seed even after the rank-specific augmentation initializer runs.
        base_seed = (worker_info.seed - worker_info.id) % (2**31)
        shared = (base_seed + epoch) % (2**31)
        return shared, (torch.initial_seed() + epoch) % (2**31)

    def _decode(self, sample: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
        """Turn one raw WebDataset sample into the ``(image, target)`` pair the transform pipeline expects.

        Decodes through :func:`~rfdetr.datasets.io_utils.decode_pil_image_bytes`, the in-memory counterpart of the
        entry point ``CocoDetection`` uses, so a shard member gets the same ``simplejpeg``-or-Pillow choice and the
        same power-of-two reduced-scale decode when ``self._draft_size`` is set (train split only — see
        :func:`draft_size_for_transforms`), plus the same annotation rescale when a draft actually reduces the
        image.

        Args:
            sample: Raw sample dict keyed by member extension.

        Returns:
            Converted and transformed ``(image, target)``.

        Raises:
            KeyError: If the sample carries no recognised image member or no ``json`` sidecar.
            ValueError: If the image member cannot supply ``num_channels`` channels; the message names the sample's
                ``__key__`` and shard ``__url__`` and chains the decoder's error.
        """
        extension = next((candidate for candidate in IMAGE_EXTENSIONS if candidate in sample), None)
        if extension is None:
            present = sorted(key for key in sample if not key.startswith("__"))
            raise KeyError(
                f"WebDataset sample {sample.get('__key__', '?')} has no image member "
                f"(looked for {', '.join(IMAGE_EXTENSIONS)}); found {present}."
            )
        if "json" not in sample:
            raise KeyError(f"WebDataset sample {sample.get('__key__', '?')} has no 'json' annotation sidecar.")

        try:
            image, (x_scale, y_scale) = decode_pil_image_bytes(
                sample[extension], self._draft_size, num_channels=self._num_channels
            )
        except ValueError as exc:
            raise ValueError(
                f"WebDataset sample {sample.get('__key__', '?')} from shard {sample.get('__url__', '?')}: {exc}"
            ) from exc
        metadata = json.loads(sample["json"])
        annotations = metadata["annotations"]
        source = self._source
        if not source._warned_stored_frame_labels:
            # Checked at full resolution, where the boxes were drawn: a draft rounds each axis up on its own, which can
            # push a box on the stored edge past what the turned frame allows once it is scaled.
            source._warned_stored_frame_labels = _warn_if_labels_follow_stored_pixels(
                sample[extension],
                annotations,
                (round(image.width / x_scale), round(image.height / y_scale)),
                label=f"WebDataset sample {sample.get('__key__', '?')} from shard {sample.get('__url__', '?')}",
            )
        if (x_scale, y_scale) != (1.0, 1.0):
            annotations = [scale_coco_annotation(annotation, x_scale, y_scale) for annotation in annotations]
        target: dict[str, Any] = {"image_id": metadata["image_id"], "annotations": annotations}
        image, target = self.prepare(image, target)
        if self._transforms is not None:
            image, target = self._transforms(image, target)
        return image, target

    def _shard_paths(self) -> list[Path]:
        """Validate every entry of the on-disk index before assigning shards to workers.

        Returns:
            Local shard paths in index order.

        Raises:
            ValueError: If a shard entry is absolute or resolves outside ``self._shard_dir``.
        """
        return [resolve_within(self._shard_dir, shard) for shard in self.index.shards]

    def _read_ranges(self, ranges: Iterator[tuple[int, int, int]]) -> Iterator[dict[str, Any]]:
        """Read the raw samples in this worker's spans, opening one local archive at a time.

        Every sample read is checked against the key the packer gave its position in the split, so a seek point or a
        missing sample that disagrees with the index raises :class:`tarfile.ReadError` instead of repeating some samples
        and skipping others.
        """
        for shard, start, stop in ranges:
            path = resolve_within(self._shard_dir, self.index.shards[shard])
            yield from iter_shard_range(
                path,
                _shard_url(path),
                start,
                stop,
                self.index.seek_point(shard, start),
                first_position=self._shard_starts[shard],
            )

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        """Iterate this worker's share of the split.

        A counted training index supplies sample ranges. An evaluation stream or an older index without counts
        uses WebDataset's rank and worker splitters on whole shards. Those splitters run before WebDataset's own
        shuffler, so shuffle the input path list first when the assignment should change between epochs.

        Returns:
            Iterator over ``(image, target)`` pairs.

        Raises:
            ValueError: If a counted index has no planned quota for this DataLoader worker, because
                :meth:`configure_epoch` was given fewer workers than the DataLoader runs.
        """
        wds = _require_webdataset()
        shard_seed, buffer_seed = self._epoch_seeds()
        quotas = self._worker_samples
        if quotas is not None and self.index.samples_per_shard:
            worker = torch.utils.data.get_worker_info()
            if worker is not None and worker.id >= len(quotas):
                raise ValueError(
                    f"WebDatasetDetection({self._split!r}) was configured for {len(quotas)} worker(s), but the "
                    f"DataLoader has {worker.num_workers}. Pass the DataLoader's num_workers to configure_epoch()."
                )
            rank = self._rank if self._rank is not None else wds.utils.pytorch_worker_info()[0]
            ranges = worker_shard_ranges(
                self.index.samples_per_shard,
                quotas,
                rank=rank,
                worker_id=worker.id if worker is not None else 0,
                seed=shard_seed if self._shard_shuffle > 0 else None,
            )
            raw = self._read_ranges(ranges)
            if self._shuffle_buffer > 0:
                raw = wds.shuffle(self._shuffle_buffer, seed=buffer_seed)(raw)
            return map(self._decode, raw)

        paths = self._shard_paths()
        if self._shard_shuffle > 0:
            random.Random(shard_seed).shuffle(paths)
        nodesplitter = (
            wds.split_by_node
            if self._rank is None or self._world_size is None
            else _fixed_node_splitter(self._rank, self._world_size)
        )
        # StreamingOpen parses URLs and opens the path component literally. Quoting '#' as '%23' would
        # therefore open a different file. Keep Path objects until open, and let WebDataset handle the tar.
        # Match the WebDataset wrapper's whole-shard buffer when direct callers pass True.
        shard_buffer = 100 if self._shard_shuffle is True else self._shard_shuffle
        pipeline = wds.DataPipeline(
            partial(iter, paths),
            nodesplitter,
            wds.split_by_worker,
            wds.shuffle(shard_buffer, seed=shard_seed),
            _open_local_shards,
            wds.tariterators.tar_file_expander,
            wds.tariterators.group_by_keys,
        )
        if self._shuffle_buffer > 0:
            pipeline.append(wds.shuffle(self._shuffle_buffer, seed=buffer_seed))
        pipeline.append(wds.map(self._decode))
        if quotas is not None:
            # An index without per-shard counts can assign only whole shards and equal worker quotas.
            pipeline = pipeline.with_epoch(quotas[0])
        iterator: Iterator[tuple[Any, Any]] = iter(pipeline)
        return iterator


def plan_samples_per_worker(
    total_samples: int, *, batch_size: int, num_workers: int, world_size: int = 1, grad_accum_steps: int = 1
) -> int:
    """Return an equal worker quota for whole-shard training with an index that lacks per-shard counts.

    Each worker emits full micro-batches; accumulation windows belong to the rank, not each worker. Flooring to
    ``batch_size * grad_accum_steps / gcd(workers, grad_accum_steps)`` makes the aggregate rank batch count a
    multiple of the accumulation factor, so ``drop_last=True`` never actually drops anything and PTL never
    fires the optimizer on a partial accumulation window
    (https://github.com/Lightning-AI/pytorch-lightning/issues/19987) — the streaming counterpart of what
    :class:`~rfdetr.training.module_data.GradAccumAlignedDataset` pads the map-style loader to.

    Args:
        total_samples: Samples in the split, across all ranks.
        batch_size: Per-rank micro-batch size.
        num_workers: DataLoader workers per rank; ``0`` counts as one iterating process.
        world_size: Number of distributed ranks sharing the split.
        grad_accum_steps: Micro-batches accumulated per optimizer step.

    Returns:
        Samples each worker yields per epoch.

    Raises:
        ValueError: If the split cannot fill full worker batches and complete rank accumulation windows.

    Examples:
        >>> plan_samples_per_worker(1000, batch_size=4, num_workers=2)
        500
        >>> plan_samples_per_worker(1000, batch_size=16, num_workers=3)
        320
        >>> plan_samples_per_worker(1000, batch_size=4, num_workers=2, grad_accum_steps=8)
        496
    """
    workers = max(1, num_workers)
    accumulation = max(1, grad_accum_steps)
    window = batch_size * (accumulation // gcd(workers, accumulation))
    per_worker = total_samples // (max(1, world_size) * workers)
    per_worker -= per_worker % window
    if per_worker < window:
        raise ValueError(
            f"A split of {total_samples} samples cannot fill one accumulation window across workers: "
            f"each worker needs a multiple of {window} samples "
            f"(batch_size={batch_size}, grad_accum_steps={grad_accum_steps}) across {world_size} "
            f"rank(s) x {workers} worker(s). Lower num_workers, batch_size or grad_accum_steps, or pack more "
            "samples."
        )
    return per_worker


def _seed_streaming_worker(
    worker_id: int, *, rank: int, workers: int, initialize: Callable[[int], None] | None
) -> None:
    """Separate rank-local augmentation RNGs from the loader's shared shard-order seed.

    PyTorch stores its original seed in WorkerInfo before this callback. Preserve that immutable value for shard
    partitioning, then seed torch, NumPy and random for this global worker and invoke the caller's hook last.
    """
    seed = (torch.initial_seed() + rank * workers) % (2**64)
    torch.manual_seed(seed)
    np.random.seed(seed % (2**32))
    random.seed(seed)
    if initialize is not None:
        initialize(worker_id)


def build_webdataset_loader(
    dataset: WebDatasetDetection,
    *,
    batch_size: int,
    collate_fn: Callable[[list[tuple[Any, Any]]], tuple[Any, ...]],
    num_workers: int,
    pin_memory: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
    worker_init_fn: Callable[[int], None] | None = None,
    fixed_epoch: bool = True,
    world_size: int | None = None,
    rank: int | None = None,
    grad_accum_steps: int = 1,
) -> DataLoader[Any]:
    """Build the loader that streams *dataset*.

    This returns a stock :class:`~torch.utils.data.DataLoader` rather than ``webdataset.WebLoader``. ``WebLoader`` is
    a fluid-interface wrapper that *constructs* the very same ``DataLoader`` and then hides it behind a
    ``DataPipeline``, which drops both ``__len__`` and the ``DataLoader`` type. RF-DETR needs the length:
    ``trainer.estimated_stepping_batches`` derives the LR schedule and the drop schedule from it, and ``WebLoader``
    only offers ``with_length()``, which fakes a length without guaranteeing it. The value ``WebLoader`` adds on top —
    post-loader ``unbatched().shuffle().batched()`` rebatching across workers — would break exactly that length
    guarantee. Streaming behaviour is identical either way: it comes from the pipeline inside *dataset*, not from the
    loader class.

    ``webdataset`` is imported here even though the loader itself does not use it, so a missing optional extra fails
    in the main process with an actionable message instead of inside a worker on the first batch.

    Args:
        dataset: The streaming dataset to wrap.
        batch_size: Per-rank micro-batch size.
        collate_fn: Batch collation callable, normally the DataModule's block-size-aware one.
        num_workers: DataLoader worker processes.
        pin_memory: Stage batches in pinned host memory before the device copy.
        persistent_workers: Keep workers alive between epochs.
        prefetch_factor: Batches prefetched per worker, or ``None`` for the DataLoader default.
        worker_init_fn: Per-worker initialisation hook. The CPU augmentation stack draws from NumPy and ``random``,
            which PyTorch does not seed per worker, so this needs the same seeding hook the map-style loaders use.
        fixed_epoch: Plan a fixed-length epoch and drop partial batches. ``True`` for training, where a known length
            drives the LR schedule; ``False`` for evaluation, where every sample must be seen exactly once.
        world_size: Distributed ranks sharing the split. ``None`` reads it from the active process group.
        rank: This process's rank. ``None`` reads it from the active process group. See
            :func:`_fixed_node_splitter` for why the loader resolves this once here rather than letting each
            DataLoader worker re-resolve it independently.
        grad_accum_steps: Micro-batches accumulated per optimizer step. Only used for fixed training epochs.

    Returns:
        A ``DataLoader`` over its own copy of *dataset*, so building another loader on *dataset* leaves this one's
        length, rank and samples unchanged. *dataset* itself records the plan of the latest loader. Building on the
        ``dataset`` of a loader returned here is building on *dataset*. A loader rebuilt for the same rank and world
        size continues the shuffled epochs already streamed, so every rank must stream the same number of them. With
        *persistent_workers* the ranks must also rebuild after the same epoch: those workers count epochs themselves,
        so a loader rebuilt on one rank alone cannot continue from them.

    Raises:
        ValueError: If ``rank`` is outside ``[0, world_size)``, *dataset* already backs a loader of the other mode
            (training versus evaluation), training cannot fill one global accumulation window, evaluation would leave
            a rank empty, or an index without sample counts cannot supply the requested whole-shard assignment.
    """
    _require_webdataset()
    # A loader's own copy holds a live plan, so plan on the dataset it was made from.
    dataset = dataset._source
    ranks = _distributed_world_size() if world_size is None else world_size
    resolved_rank = _distributed_rank() if rank is None else rank
    if not 0 <= resolved_rank < ranks:
        raise ValueError(f"rank={resolved_rank} is outside world_size={ranks}.")
    if dataset._loader_fixed_epoch is not None and dataset._loader_fixed_epoch != fixed_epoch:
        # The dataset records one epoch plan: an evaluation loader would unplan it, and a training loader would give
        # an evaluation dataset a fixed length.
        modes = ("evaluation", "training")
        raise ValueError(
            f"WebDatasetDetection({dataset.index.split!r}) already backs a {modes[dataset._loader_fixed_epoch]} "
            f"loader, and a {modes[fixed_epoch]} loader would change its epoch plan. Build a separate "
            "WebDatasetDetection for each loader mode."
        )
    dataset.configure_distribution(rank=resolved_rank, world_size=ranks)
    if not fixed_epoch:
        dataset._worker_samples = None
    shard_count = len(dataset.index.shards)
    if not fixed_epoch and ranks > shard_count:
        raise ValueError(
            f"Split {dataset.index.split!r} has {shard_count} shard(s) for {ranks} evaluation rank(s). "
            "Pack at least one shard per rank so every rank enters the evaluation loop."
        )
    if fixed_epoch:
        workers = max(1, num_workers)
        if dataset.index.samples_per_shard:
            quotas = plan_worker_samples(
                dataset.total_samples,
                batch_size=batch_size,
                num_workers=num_workers,
                world_size=ranks,
                grad_accum_steps=grad_accum_steps,
            )
            tail_settings = "batch_size or grad_accum_steps"
        else:
            slots = ranks * workers
            if shard_count < slots:
                raise ValueError(
                    f"Split {dataset.index.split!r} has {shard_count} shard(s), which cannot cover {slots} rank/worker "
                    "slots with an index without samples_per_shard. Re-pack the split or use fewer ranks or workers."
                )
            # 1 - floor(n / s) / (n / s) reduced to one division, so a shortfall of exactly 30% (or 5%) equals its
            # threshold instead of landing a rounding error above it.
            deficit = (shard_count % slots) / shard_count
            if deficit > SHARD_SKEW_RAISE_FRACTION:
                raise ValueError(
                    f"Split {dataset.index.split!r}: the smallest worker gets {deficit:.0%} fewer shards than average. "
                    "Re-pack the split to enable sample-range training."
                )
            if deficit > SHARD_SKEW_WARN_FRACTION:
                logger.warning(
                    "Split %r: the smallest worker gets %.0f%% fewer shards than average and may repeat samples. "
                    "Re-pack to enable sample-range training.",
                    dataset.index.split,
                    100 * deficit,
                )
            quota = plan_samples_per_worker(
                dataset.total_samples,
                batch_size=batch_size,
                num_workers=num_workers,
                world_size=ranks,
                grad_accum_steps=grad_accum_steps,
            )
            quotas = (quota,) * workers
            # Without per-shard counts each worker's quota is rounded down on its own, so workers add to the tail.
            tail_settings = "batch_size, grad_accum_steps or num_workers"
        dataset._worker_samples = quotas
        rank_samples = sum(quotas)
        seen = ranks * rank_samples
        logger.info(
            "Split %r: fixed training epoch plans %d of %d samples across %d rank(s), %d batches per rank.",
            dataset.index.split,
            seen,
            dataset.total_samples,
            ranks,
            rank_samples // batch_size,
        )
        dropped = dataset.total_samples - seen
        if dropped > SHARD_SKEW_WARN_FRACTION * dataset.total_samples:
            logger.warning(
                "Split %r: %d of %d samples are never seen this epoch because they do not fill "
                "the last accumulation window. Reduce %s to shorten the tail.",
                dataset.index.split,
                dropped,
                dataset.total_samples,
                tail_settings,
            )
    elif ranks > 1:
        # Every rank has at least one shard (checked above), so this alone cannot deadlock the way the
        # empty-rank case does — but an uneven split still gives ranks different per-rank batch counts, and a
        # rank that finishes its evaluation loop and reaches epoch-end collectives (DDP forward, sync_dist=True
        # logging) before its busiest sibling can wait indefinitely there instead. Equalizing per-rank
        # evaluation batch counts (or another coordinated uneven-input strategy) is not implemented here; this
        # only surfaces the risk so a stuck evaluation run has a documented, checkable cause.
        per_shard = dataset.index.samples_per_shard
        if len(per_shard) == shard_count:
            rank_totals = [sum(per_shard[position::ranks]) for position in range(ranks)]
            busiest, quietest = max(rank_totals), min(rank_totals)
            if busiest > 0 and (busiest - quietest) / busiest > SHARD_SKEW_WARN_FRACTION:
                logger.warning(
                    "Split %r has an uneven per-rank sample split for evaluation across %d rank(s): the "
                    "busiest rank holds %d samples against the quietest rank's %d, so they produce different "
                    "numbers of evaluation batches. This module does not equalize per-rank evaluation batch "
                    "counts, so a rank that reaches epoch-end collectives before its busiest sibling can wait "
                    "indefinitely there. A simple mean-of-per-rank-means reduction over a logged metric (not "
                    "mAP, which this training loop accumulates through a dedicated, correctly sample-weighted "
                    "metric object) would also under- or over-weight the quieter rank's batches relative to its "
                    "actual sample count. Re-pack with a smaller --max-shard-mb (aim for a shard count that "
                    "divides %d) to reduce the imbalance.",
                    dataset.index.split,
                    ranks,
                    busiest,
                    quietest,
                    ranks,
                )
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "drop_last": fixed_epoch,
        "collate_fn": collate_fn,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "worker_init_fn": partial(
            _seed_streaming_worker, rank=resolved_rank, workers=max(1, num_workers), initialize=worker_init_fn
        ),
        # All ranks draw the same worker base seed even when their global RNG states differ. Loaders rebuilt for one
        # rank share the generator, so workers do not start again from the first epoch's seed.
        "generator": dataset._loader_generators.setdefault(
            (resolved_rank, ranks), torch.Generator().manual_seed(dataset._seed % (2**64))
        ),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor
    stream = dataset._detach_stream()
    stream._loader_fixed_epoch = fixed_epoch
    loader = DataLoader(stream, **loader_kwargs)
    dataset._loader_fixed_epoch = fixed_epoch
    return loader


def build_webdataset(image_set: str, args: Any, resolution: int | tuple[int, int]) -> WebDatasetDetection:
    """Build the WebDataset-backed dataset for *image_set*.

    Reuses the loose-file transform pipeline unchanged, so a packed split trains through exactly the same CPU
    augmentation stack — including the optional Albumentations backend — as the directory it was packed from.

    Non-train splits adopt the train split's label mapping, for the same reason
    :func:`~rfdetr.datasets.coco.build_roboflow_from_coco` does: deriving indices per split shifts them whenever a
    split's annotation coverage of a grouping category differs from the train split's.

    Args:
        image_set: Split identifier, optionally suffixed (``"val_speed"`` reads the ``val`` shards).
        args: Merged model/train namespace, as built by :func:`rfdetr._namespace._namespace_from_configs`.
        resolution: Target resolution in pixels: a side length, or ``(height, width)``.

    Returns:
        The streaming dataset for that split.

    Raises:
        FileNotFoundError: If ``args.dataset_dir`` does not exist.
        NotImplementedError: If keypoint training is requested.
    """
    root = Path(args.dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"WebDataset shard directory {root} does not exist")
    if getattr(args, "use_grouppose_keypoints", False):
        raise NotImplementedError(
            "dataset_file='webdataset' does not support keypoint training: the keypoint label space is inferred from "
            "a whole parsed COCO annotation file, which a shard index does not carry. Use dataset_file='coco', "
            "'roboflow' or 'yolo' for keypoints."
        )

    split = image_set.split("_", maxsplit=1)[0]
    is_train = split == "train"
    include_masks = getattr(args, "segmentation_head", False)
    aug_config = getattr(args, "aug_config", None)
    scale_jitter = getattr(args, "scale_jitter", True)
    gpu_postprocess = is_gpu_postprocess(resolve_backend_for_build(getattr(args, "augmentation_backend", "cpu")))
    transform_factory = (
        make_coco_transforms_square_div_64 if getattr(args, "square_resize_div_64", False) else make_coco_transforms
    )
    multi_scale = MultiScale.from_value(getattr(args, "multi_scale", False))
    transforms = transform_factory(
        image_set,
        resolution,
        multi_scale=multi_scale is not MultiScale.OFF,
        expanded_scales=getattr(args, "expanded_scales", False),
        skip_random_resize=multi_scale is not MultiScale.PER_SAMPLE,
        patch_size=getattr(args, "patch_size", 16),
        num_windows=getattr(args, "num_windows", 4),
        aug_config=aug_config,
        scale_jitter=scale_jitter,
        gpu_postprocess=gpu_postprocess,
        uint8_transfer=getattr(args, "uint8_transfer", False),
        keypoint_flip_pairs=None,
    )

    if is_train:
        cat2label = None
    else:
        # Both indexes are read so a policy mismatch is refused rather than silently honoured. Passing None for a
        # "raw" train split would let this split derive its own mapping from its own index, so a train split
        # packed "raw" beside a val split packed "remap" would evaluate remapped labels against raw-trained
        # predictions — wrong numbers, no error. This makes a packed 'train' index mandatory even to evaluate a
        # shard directory that only ever packed val/test — the exception below exists so that requirement
        # surfaces as its own clear message rather than as "No WebDataset index for split 'train'", which reads
        # as though 'train' itself were the split being requested.
        try:
            train_index = read_shard_index(root, "train")
        except WebDatasetSplitUnavailableError as exc:
            raise WebDatasetSplitUnavailableError(
                f"Evaluating split {split!r} needs a packed 'train' index in {root} to adopt its label space "
                f"(category_ids policy) — {split!r} being packed is not enough by itself. Pack 'train' too, or "
                f"pass cat2label explicitly to WebDatasetDetection to bypass this adoption."
            ) from exc
        split_index = read_shard_index(root, split)
        if split_index.category_ids != train_index.category_ids:
            raise ValueError(
                f"Split {split!r} was packed with category_ids={split_index.category_ids!r} but the train split "
                f"was packed with {train_index.category_ids!r}. The two label spaces do not match, so evaluation "
                "would score predictions against different class indices than training used. Re-pack both splits "
                "with the same --category-ids."
            )
        cat2label = train_index.cat2label()
        _warn_on_category_name_mismatch(train_index.categories, split_index.categories, split, cat2label)
    draft_size = draft_size_for_transforms(
        image_set,
        resolution,
        multi_scale=MultiScale.from_value(getattr(args, "multi_scale", False)) is not MultiScale.OFF,
        expanded_scales=getattr(args, "expanded_scales", False),
        patch_size=getattr(args, "patch_size", 16),
        num_windows=getattr(args, "num_windows", 4),
        scale_jitter=scale_jitter,
        include_masks=include_masks,
    )
    logger.info("Building WebDataset %s dataset at resolution %s from %s", image_set, resolution, root)
    dataset = WebDatasetDetection(
        root,
        split,
        transforms=transforms,
        include_masks=include_masks,
        cat2label=cat2label,
        shuffle_buffer=DEFAULT_SHUFFLE_BUFFER if is_train else 0,
        shard_shuffle=DEFAULT_SHARD_SHUFFLE if is_train else 0,
        seed=int(getattr(args, "seed", 0) or 0),
        draft_size=draft_size,
        num_channels=getattr(args, "num_channels", 3),
    )
    if not is_train:
        # Evaluation indexes may omit categories; names must follow the same train-owned label space as labels.
        dataset._label_categories = train_index.categories
    return dataset
