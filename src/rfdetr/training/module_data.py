# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""LightningDataModule for RF-DETR dataset construction and loaders."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from copy import copy
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import torch
import torch.utils.data
from pytorch_lightning import LightningDataModule
from pytorch_lightning.overrides.distributed import UnrepeatedDistributedSampler
from torch.utils.data import DataLoader

from rfdetr._namespace import _namespace_from_configs
from rfdetr.config import AugmentationBackend, ModelConfig, MultiScale, TrainConfig
from rfdetr.datasets import build_dataset
from rfdetr.datasets._aug_utils import IMAGENET_MEAN, IMAGENET_STD, cycle_channel_stats
from rfdetr.datasets.aug_configs import AUG_CONFIG
from rfdetr.datasets.transforms import Normalize
from rfdetr.datasets.webdataset.index import WebDatasetSplitUnavailableError, category_names_by_label
from rfdetr.datasets.webdataset.load import WebDatasetDetection, build_webdataset_loader
from rfdetr.datasets.yolo import YoloSplitUnavailableError
from rfdetr.utilities.box_ops import box_xyxy_to_cxcywh
from rfdetr.utilities.distributed import _is_launcher_main_process, is_main_process
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import PackedTargets, make_collate_fn

logger = get_logger()


_Collate = Callable[[list[tuple[Any, ...]]], tuple[Any, ...]]


def _collate_transfer_images(
    batch: list[tuple[Any, ...]], *, collate: _Collate, gpu_postprocess: bool
) -> tuple[Any, ...]:
    """Collate bytes directly, promoting mixed batches to the existing float representation.

    A CPU augmentation can emit floats for just some samples. The collator allocates from the first image's dtype, so
    both orders must be converted before stacking. Target coordinates have already been transformed per image.

    Args:
        batch: Images and annotations for a training batch.
        collate: Collator with the configured padding and target packing policy.
        gpu_postprocess: Keep pixels in unit range for batch-side augmentation.

    Returns:
        The collated images and annotations.
    """
    if any(sample[0].dtype != batch[0][0].dtype for sample in batch[1:]):
        normalize = Normalize()
        prepared = []
        for image, *annotations in batch:
            if image.dtype == torch.uint8:
                image = image.float().mul_(1.0 / 255)
                if not gpu_postprocess:
                    image, _ = normalize(image)
            prepared.append((image, *annotations))
        batch = prepared
    return collate(batch)


def _extra_names_above_a_class(names: list[str], dataset_names: list[str]) -> list[str]:
    """Return the entries of *names* that push the dataset's own names out of their label positions.

    A shift needs *dataset_names* to appear in *names* in order with at least one other entry above one of them —
    the shape a ``class_names`` read from every category of a Roboflow COCO export has, where each unannotated
    grouping category sits above the classes it groups and moves every one of them down a slot. Extra entries below
    the last dataset name leave every position intact, so they are not returned: that list is longer than the label
    space, not shifted against it.

    Args:
        names: Explicit ``class_names``.
        dataset_names: Label-indexed names read from the dataset.

    Returns:
        The extra entries above the dataset's names, in order. Empty when *dataset_names* is not an ordered
        subsequence of *names*, or when nothing sits above it.

    Examples:
        >>> _extra_names_above_a_class(["animals", "cat", "dog"], ["cat", "dog"])
        ['animals']
        >>> _extra_names_above_a_class(["person", "vehicle", "car"], ["person", "car"])
        ['vehicle']

        A trailing extra name shifts nothing, and neither does a list that reorders or renames instead:

        >>> _extra_names_above_a_class(["cat", "dog", "bird"], ["cat", "dog"])
        []
        >>> _extra_names_above_a_class(["cat", "bird"], ["cat", "dog"])
        []
    """
    extra_names: list[str] = []
    matched = 0
    for name in names:
        if matched == len(dataset_names):
            # Every dataset name has found its position; whatever is left only lengthens the list.
            break
        if name == dataset_names[matched]:
            matched += 1
        else:
            extra_names.append(name)
    if matched < len(dataset_names):
        return []
    return extra_names


def _check_class_names_match_dataset(
    class_names: Sequence[str] | None, dataset_class_names: Sequence[str] | None, *, labels_remapped: bool
) -> None:
    """Fail fast when ``TrainConfig.class_names`` cannot line up with the dataset's labels.

    Explicit ``class_names`` name the model's classes by position, in checkpoints and in ``predict()`` output. A list
    that holds the dataset's names in order with extra entries above them is what a Roboflow COCO export gives when
    every entry of its ``categories`` list is read: a grouping category (``"animals"`` over ``"cat"``, ``"dog"``) has
    no annotations and is not part of the label space (#609), so every class below it is off by one. Such an export
    may group anywhere in the list and more than once — :func:`~rfdetr.datasets.coco.filter_parent_categories` drops
    every unannotated parent it finds, not just a leading one — so any number of extra entries above a class raises,
    naming each. A difference in length that shifts nothing warns instead. A list of the same length is a rename and
    passes, unless it is the dataset's own names reordered — that warns too, because a reorder labels every moved
    class as the one that took its place, and only the caller can say whether renaming one class to another's name
    was the intent.

    Only a dataset that remaps its category ids to contiguous label indices is compared at all — a Roboflow COCO
    export (:func:`~rfdetr.datasets.coco.build_roboflow_from_coco`) or a webdataset packed with
    ``category_ids="remap"``. A raw-id dataset (``dataset_file="coco"`` or ``"o365"``, a ``"raw"``-packed webdataset)
    labels every object by its source category id, so the ``class_names`` that is correct there carries a placeholder
    for every unused id — a leading one for the id ``0`` no COCO export uses — which is indistinguishable from the
    Roboflow shift above. Comparing the two could reject a correct list and name the wrong remediation.

    A remapped dataset that reserves label ``0`` as an unnamed background slot (keypoint models) is compared like any
    other: the slot makes the two lists differ in length, which warns. An empty name used to skip the comparison
    outright, which disabled it for every dataset carrying a category literally named ``""`` — and filtering the empty
    entries out instead would renumber the very positions being checked.

    Args:
        class_names: ``TrainConfig.class_names``, or ``None`` when not set.
        dataset_class_names: Label-indexed names read from the dataset, or ``None`` when unknown.
        labels_remapped: Whether the dataset assigns labels by remapping category ids to contiguous indices.
            ``False`` skips the comparison entirely.

    Raises:
        ValueError: If ``class_names`` holds the dataset's names in order with one or more extra entries above them.

    Warns:
        A ``WARNING`` record on the ``rf-detr`` logger — not a :mod:`warnings` warning, which a ``stacklevel`` could
        only ever attribute to Lightning's own hook dispatcher — when ``class_names`` differs from the dataset's
        names in a way that shifts nothing: the dataset's own names reordered, or any other difference in length.
        Emitted once per run rather than once per rank.

    Examples:
        >>> _check_class_names_match_dataset(["cat", "dog"], ["cat", "dog"], labels_remapped=True)
        >>> _check_class_names_match_dataset(["Katze", "Hund"], ["cat", "dog"], labels_remapped=True)

        Raw category ids, where the correct list carries a placeholder for the unused id ``0``:

        >>> _check_class_names_match_dataset(["-", "cat", "dog"], ["", "cat", "dog"], labels_remapped=False)

        >>> names, dataset_names = ["animals", "cat", "dog"], ["cat", "dog"]
        >>> _check_class_names_match_dataset(names, dataset_names, labels_remapped=True)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: class_names has 3 entries but the dataset has 2 classes ['cat', 'dog']. ...

        A parent listed between two classes shifts the ones below it just the same:

        >>> names, dataset_names = ["person", "vehicle", "car"], ["person", "car"]
        >>> _check_class_names_match_dataset(names, dataset_names, labels_remapped=True)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        ValueError: ... The extra entries — 'vehicle' — are not classes the dataset annotates, ...
    """
    if class_names is None or not dataset_class_names or not labels_remapped:
        return
    names, dataset_names = list(class_names), list(dataset_class_names)
    if sorted(names) == sorted(dataset_names) and names != dataset_names:
        # Same names, different order: the length check below cannot see this, and it is the one mismatch that
        # gives every moved class the name of the class that took its place.
        message = (
            f"class_names {names} holds the dataset's own names in a different order ({dataset_names}). Predictions "
            "and checkpoints name classes by their position in class_names, so every moved class is labelled as the "
            "one now standing in its place. Leave class_names unset to take the dataset's order, unless this order "
            "is a deliberate renaming of one class to another's name."
        )
    elif len(names) == len(dataset_names):
        return
    elif extra_names := _extra_names_above_a_class(names, dataset_names):
        listed = ", ".join(repr(name) for name in extra_names)
        shift = "one" if len(extra_names) == 1 else str(len(extra_names))
        raise ValueError(
            f"class_names has {len(names)} entries but the dataset has {len(dataset_names)} classes {dataset_names}. "
            f"The extra entries — {listed} — are not classes the dataset annotates, the way a Roboflow COCO export "
            "lists a top-level category above the classes it groups, so every class name below them would be shifted "
            f"by {shift}. Pass class_names={dataset_names!r}, or leave class_names unset to use the dataset's names."
        )
    else:
        message = (
            f"class_names has {len(names)} entries but the dataset has {len(dataset_names)} classes {dataset_names}. "
            "Predictions and checkpoints name classes by their position in class_names, so the names may not match "
            "the dataset's labels."
        )
    # ``setup("fit")`` is a per-rank hook, and the dataset-grid render in ``RFDETR.train`` calls it before
    # ``trainer.fit()`` initializes ``torch.distributed``, where ``get_rank()`` reports 0 in every process.
    # :func:`~rfdetr.utilities.distributed.is_main_process` answers the first case from the real global rank and
    # ``_is_launcher_main_process`` the second from the launcher's environment, so a run emits this once rather
    # than once per rank.
    if is_main_process() and _is_launcher_main_process():
        logger.warning(message)


_MIN_TRAIN_BATCHES = 5

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def _worker_init_fn(worker_id: int) -> None:
    """Seed NumPy and the ``random`` module per DataLoader worker.

    PyTorch initializes the Torch, NumPy and Python random generators before calling this hook. The hook reseeds
    the latter two from ``torch.initial_seed()`` to keep their streams repeatable and distinct across workers.
    Albumentations owns separate generators that :class:`~rfdetr.datasets.transforms.AlbumentationsWrapper`
    seeds when each worker first uses the wrapper.

    Args:
        worker_id: Index of the DataLoader worker (unused; seed is derived from the per-worker torch seed).
    """
    import random

    import numpy as np

    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def _has_cuda_device() -> bool:
    """Return ``True`` when the runtime has a CUDA accelerator available.

    Uses the fork-safe global ``DEVICE`` constant instead of direct ``torch.cuda.is_available()`` calls to avoid
    creating a CUDA context in fork-based notebook/DDP workflows.
    """
    from rfdetr.config import DEVICE

    return str(DEVICE).startswith("cuda")


class GradAccumAlignedDataset(torch.utils.data.Dataset[Any]):
    """Dataset wrapper that pads length to a multiple of ``effective_batch_size * world_size``, optionally above a
    minimum.

    Workaround for https://github.com/Lightning-AI/pytorch-lightning/issues/19987: PTL fires the optimizer on partial
    accumulation windows at the tail of the dataset, causing the last optimizer step to be under-scaled.  Padding the
    dataset to a multiple of ``effective_batch_size * world_size`` ensures that ``drop_last=True`` on the DataLoader
    becomes a true no-op — every accumulation window is always complete.

    Padding indices are drawn randomly from the original dataset.  Because RF-DETR uses online augmentation, each padded
    sample receives a fresh random augmentation at ``__getitem__`` time, so it behaves like a new training example
    rather than a true duplicate.

    This wrapper can be removed once the upstream PTL issue is resolved.

    Args:
        dataset: The underlying dataset to wrap.
        effective_batch_size: ``batch_size * grad_accum_steps``.
        world_size: Number of DDP processes (default 1 for single-GPU/CPU).
            The alignment unit is ``effective_batch_size * world_size`` so that after PTL's ``DistributedSampler``
            splits samples across ranks each rank still receives an exact multiple of ``effective_batch_size``.
        minimum_length: Optional minimum padded length before alignment. This lets DDP repeat short datasets through a
            dataset wrapper that Lightning can safely partition instead of a replacement sampler that Lightning would
            discard when injecting ``DistributedSampler``.
    """

    def __init__(
        self,
        dataset: torch.utils.data.Dataset[Any],
        effective_batch_size: int,
        world_size: int = 1,
        minimum_length: int | None = None,
    ) -> None:
        if effective_batch_size < 1:
            raise ValueError(f"effective_batch_size must be >= 1, got {effective_batch_size}")
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")

        self._dataset = dataset
        self._dataset_length = len(dataset)  # type: ignore[arg-type]
        pad_unit = effective_batch_size * world_size
        target_length = max(self._dataset_length, minimum_length or 0)
        aligned_length = target_length + (pad_unit - target_length % pad_unit) % pad_unit
        pad_count = aligned_length - self._dataset_length
        pad_index_generator = torch.Generator()
        pad_index_generator.manual_seed(0)
        self._pad_indices: list[int] = (
            torch.randint(
                0,
                self._dataset_length,
                (pad_count,),
                generator=pad_index_generator,
            ).tolist()
            if pad_count > 0
            else []
        )
        self._length = self._dataset_length + pad_count

    def __len__(self) -> int:
        """Return the padded dataset length (always a multiple of the alignment unit)."""
        return self._length

    def __getitem__(self, idx: int) -> Any:
        """Return the item at the (possibly remapped) index."""
        # pad_indices are fixed at __init__ time; same indices reused every epoch
        # (different augmentations per epoch due to online augmentation)
        dataset_idx = idx if idx < self._dataset_length else self._pad_indices[idx - self._dataset_length]
        return self._dataset[dataset_idx]


class RFDETRDataModule(LightningDataModule):
    """LightningDataModule wrapping RF-DETR dataset construction and data loading.

    Args:
        model_config: Architecture configuration (used for resolution, patch_size, etc.).
        train_config: Training hyperparameter configuration (used for dataset params).
    """

    def __init__(self, model_config: ModelConfig, train_config: TrainConfig) -> None:
        super().__init__()
        self.model_config = model_config
        self.train_config = train_config

        # Backbone divisibility requirement: inputs with windowed attention must
        # have H and W divisible by patch_size * num_windows. The collate_fn
        # below rounds batch-max H/W up to this value so the mask accurately
        # marks every pad pixel.
        block_size = model_config.patch_size * model_config.num_windows
        if block_size <= 0:
            raise ValueError(
                "Computed collate block_size must be > 0, got "
                f"{block_size} from patch_size={model_config.patch_size} "
                f"and num_windows={model_config.num_windows}."
            )
        self._collate_fn = make_collate_fn(
            block_size=block_size,
            pack=train_config.pack_targets,
        )
        # Training only. Padding the eval loaders would feed the filler rows to COCO matching as real
        # ground truth and quietly deflate mAP, and evaluation does not need shape stability anyway.
        # Carries pack=train_config.pack_targets too: padding runs first in the collate seam (see
        # make_collate_fn), so a training batch with both options set still packs, and packs every
        # sample at one uniform shape instead of the variable-length one.
        self._collate_fn_train = make_collate_fn(
            block_size=block_size,
            pack=train_config.pack_targets,
            pad_targets_to=train_config.pad_targets_to,
        )

        self._dataset_train: torch.utils.data.Dataset[Any] | None = None
        self._dataset_val: torch.utils.data.Dataset[Any] | None = None
        self._dataset_test: torch.utils.data.Dataset[Any] | None = None

        # Set by train_dataloader() when build_train_sampler() returns a custom batch sampler.
        # Public so RFDETRModelModule.on_train_epoch_start can forward set_epoch to it: PTL never
        # calls epoch hooks on a LightningDataModule (only setup/teardown/on_exception/state_dict/
        # prepare_data are forwarded), so a batch sampler's own seeded reshuffle needs this bridge
        # from the LightningModule side to advance every epoch instead of staying fixed for the run.
        self.train_batch_sampler: torch.utils.data.Sampler[list[int]] | None = None

        # GPU augmentation pipeline (Kornia); built lazily in setup("fit").
        self._kornia_pipeline: Any | None = None
        self._kornia_normalize: Any | None = None
        self._uint8_affine: tuple[torch.Tensor, torch.Tensor] | None = None
        # Resolved backend for the pending/most recent _setup_kornia_pipeline() call; set by
        # setup("fit") just before that call so _setup_kornia_pipeline can stay a zero-arg method.
        self._resolved_augmentation_backend: AugmentationBackend | None = None
        # Sentinel: True once _setup_kornia_pipeline has run (even on fallback paths
        # where _kornia_pipeline stays None), preventing redundant re-runs on repeated
        # setup("fit") calls (e.g. during validation loops in some PTL strategies).
        self._kornia_setup_done: bool = False

        self._num_workers: int = self.train_config.num_workers

        # Use the fork-safe DEVICE constant instead of torch.cuda.is_available(),
        # which creates a CUDA driver context that breaks fork-based DDP.
        from rfdetr.config import DEVICE

        accelerator = str(self.train_config.accelerator).lower()
        uses_cuda_accelerator = accelerator in {"auto", "gpu", "cuda"}
        self._pin_memory: bool = (
            (DEVICE == "cuda" and uses_cuda_accelerator)
            if self.train_config.pin_memory is None
            else bool(self.train_config.pin_memory)
        )
        self._persistent_workers: bool = (
            self._num_workers > 0
            if self.train_config.persistent_workers is None
            else bool(self.train_config.persistent_workers)
        )
        self._prefetch_factor: int | None
        if self._num_workers > 0:
            self._prefetch_factor = (
                self.train_config.prefetch_factor if self.train_config.prefetch_factor is not None else 2
            )
        else:
            self._prefetch_factor = None

    # ------------------------------------------------------------------
    # PTL lifecycle hooks
    # ------------------------------------------------------------------

    def setup(self, stage: str) -> None:
        """Build datasets for the requested stage.

        PTL calls this on every process before the corresponding dataloader method.  Datasets are built lazily — a
        dataset is only constructed once even if ``setup`` is called multiple times.

        Args:
            stage: PTL stage identifier — one of ``"fit"``, ``"validate"``,
                ``"test"``, or ``"predict"``.
        """
        resolution = self.model_config.resolution
        ns = _namespace_from_configs(self.model_config, self.train_config)
        if stage == "fit":
            requested_backend = self.train_config.augmentation_backend
            from rfdetr.datasets.kornia_transforms import (
                is_gpu_postprocess,
                require_gpu_backend_ready,
                resolve_augmentation_backend,
            )

            require_gpu_backend_ready(requested_backend, has_cuda=_has_cuda_device())
            # Resolve 'auto' to an actual backend before building datasets so that
            # gpu_postprocess in dataset builders always matches what the DataModule
            # will actually do in on_after_batch_transfer.  Without this, 'auto' on
            # a machine without CUDA/kornia would strip CPU Normalize from datasets
            # while _kornia_pipeline stays None, leaving training inputs unnormalized.
            resolved = resolve_augmentation_backend(requested_backend, has_cuda=_has_cuda_device())
            if resolved != requested_backend:
                # 'auto'/'cpu' (and legacy aliases) were resolved above only to decide the
                # DataModule-side Kornia pipeline and AUG_CONFIG injection below. Dataset
                # builders do their own environment-aware CPU sub-backend pick (Albumentations
                # vs. torchvision), so forward the simplified sentinel -- not e.g. the specific
                # TV/ALBU pick -- to stay consistent with the gpu_postprocess flag they compute.
                ns.augmentation_backend = "kornia" if is_gpu_postprocess(resolved) else "cpu"
            # ALBU forces Albumentations even when aug_config is None
            if resolved == AugmentationBackend.ALBU and ns.aug_config is None:
                ns.aug_config = AUG_CONFIG
            if self.train_config.pad_targets_to is not None and is_gpu_postprocess(resolved):
                # The Kornia GPU pipeline's own collate_boxes/unpack_boxes (_kornia_targets.py)
                # rebuild their own real/filler mask from each image's box count -- they don't know
                # about pad_targets_to's "valid" key, so they treat every padded filler row as real,
                # then unpack_boxes strips the zero-area fillers back out and leaves the fixed row
                # count (and the "valid" key itself) undone, defeating the padding this option exists
                # for. Reject the combination instead of silently losing shape stability.
                raise ValueError(
                    f"augmentation_backend='{resolved}' does not support pad_targets_to. "
                    "Set pad_targets_to=None or augmentation_backend='cpu'/'albumentations'."
                )
            if is_gpu_postprocess(resolved):
                multi_scale = MultiScale.from_value(self.train_config.multi_scale)
                if not self.train_config.square_resize_div_64 or multi_scale is MultiScale.PER_SAMPLE:
                    # on_after_batch_transfer normalizes Kornia-augmented boxes and keypoints by the padded batch
                    # canvas, not by each image's own size. Aspect-ratio resize (square_resize_div_64=False) and
                    # per-sample random resize both collate images of different sizes into that canvas, so every
                    # smaller image would get its targets shrunk toward the origin. Reject the combination instead of
                    # training on wrong targets.
                    raise ValueError(
                        f"augmentation_backend='{resolved.value}' does not support training with padded batches "
                        f"(square_resize_div_64={self.train_config.square_resize_div_64}, "
                        f"multi_scale='{multi_scale.value}'). Set square_resize_div_64=True and "
                        "multi_scale='per-batch' or 'off', or use augmentation_backend='torchvision'/'albumentations'."
                    )
            if self._dataset_train is None:
                self._dataset_train = build_dataset("train", ns, resolution)
            if self._dataset_val is None:
                if self.train_config.dataset_file == "coco" and self.model_config.use_grouppose_keypoints:
                    ns._native_coco_keypoint_cat2label = getattr(self._dataset_train, "cat2label", None)
                self._dataset_val = build_dataset("val", ns, resolution)
            dataset_class_names, labels_remapped = self._dataset_label_space(within_head=True)
            _check_class_names_match_dataset(
                self.train_config.class_names, dataset_class_names, labels_remapped=labels_remapped
            )
            # Build Kornia pipeline (once); use _kornia_setup_done so fallback paths
            # (pipeline stays None) do not re-run on repeated setup("fit") calls.
            if not self._kornia_setup_done:
                self._resolved_augmentation_backend = resolved
                self._setup_kornia_pipeline()
                self._kornia_setup_done = True
        elif stage == "validate":
            if self._dataset_val is None:
                self._dataset_val = build_dataset("val", ns, resolution)
        elif stage == "test":
            if self._dataset_test is None:
                self._dataset_test = self._build_test_dataset(ns, resolution)
        elif stage == "predict":
            if self._dataset_val is None:
                self._dataset_val = build_dataset("val", ns, resolution)

    def _build_test_dataset(self, ns: Any, resolution: int | tuple[int, int]) -> torch.utils.data.Dataset[Any]:
        """Build the dataset backing ``setup("test")``, preferring a real test split.

        ``roboflow`` and ``yolo`` datasets carry a labelled ``test`` split, so it is used directly.  A YOLO-format
        dataset is not required to declare one: a ``roboflow`` dataset whose detected format is YOLO-style routes
        through the same builder as ``dataset_file="yolo"`` (:func:`rfdetr.datasets.build_roboflow` ->
        ``build_roboflow_from_yolo``), and Roboflow's export UI does not require a test split any more than a
        hand-built YOLO dataset does. If no test images directory is found after split resolution, use the ``val`` split
        and log the substitution. Invalid test data or an unresolved in-root ``test`` declaration raises ``ValueError``.
        A ``roboflow`` export in COCO format still has to ship ``test/_annotations.coco.json``:
        its absence raises a plain ``FileNotFoundError`` from the COCO builder, which this fallback does not catch.

        ``webdataset`` uses a packed ``test`` split when the shard directory has one, and falls back to ``val`` with a
        log line when it does not — a split is only present there if someone packed it deliberately, so evaluating
        ``val`` under the name "test" without saying so would be the same silent substitution.

        ``coco`` falls back to ``val`` because its ``test`` split is unlabelled COCO test-dev and cannot be scored
        locally.  ``o365`` also falls back because its dataset builder exposes only ``train`` and ``val`` splits.

        Args:
            ns: Merged model/train config namespace forwarded to :func:`build_dataset`.
            resolution: Target resolution in pixels: a side length, or ``(height, width)``.

        Returns:
            The dataset to evaluate during the ``test`` stage.
        """
        dataset_file = self.train_config.dataset_file
        if dataset_file == "webdataset":
            try:
                return build_dataset("test", ns, resolution)
            except WebDatasetSplitUnavailableError:
                logger.warning(
                    "No 'test' shard index in %s; evaluating the 'val' split instead.",
                    self.train_config.dataset_dir,
                )
        if dataset_file in ("roboflow", "yolo"):
            try:
                return build_dataset("test", ns, resolution)
            except YoloSplitUnavailableError as exc:
                dataset_label = {"roboflow": "Roboflow", "yolo": "YOLO"}[dataset_file]
                logger.warning(
                    "No resolvable 'test' split for this %s dataset (%s); evaluating the 'val' split instead.",
                    dataset_label,
                    str(exc),
                )
        return build_dataset("val", ns, resolution)

    def _resolve_batch_size(self) -> int:
        """Return the concrete training batch size.

        Raises:
            RuntimeError: If ``train_config.batch_size == "auto"`` was never resolved. Auto-batch sizing
                probes the live model and is only performed by ``RFDETR.train()``
                (:func:`rfdetr.training.auto_batch.resolve_auto_batch_config`); the PTL CLI path does not
                resolve it automatically.
        """
        batch_size = self.train_config.batch_size
        if batch_size == "auto":
            raise RuntimeError(
                "train_config.batch_size='auto' was not resolved before dataloader construction. "
                "Auto-batch sizing requires probing the live model and is only performed by "
                "RFDETR.train(); set batch_size to a concrete integer when using the PTL CLI path directly."
            )
        return batch_size

    def _resolve_eval_batch_size(self) -> int:
        """Return the batch size for the validation, test and predict dataloaders.

        An explicit ``train_config.eval_batch_size`` wins; ``None`` (the default) falls back to the resolved
        training batch size, preserving the historical behavior of tying eval batches to the train micro-batch.
        The explicit value is returned without consulting ``batch_size``, so it stays usable even on the
        ``batch_size="auto"`` path where :meth:`_resolve_batch_size` would raise.

        Raises:
            RuntimeError: If ``eval_batch_size`` is None and ``train_config.batch_size == "auto"`` was never
                resolved (propagated from :meth:`_resolve_batch_size`).
        """
        eval_batch_size = self.train_config.eval_batch_size
        if eval_batch_size is not None:
            return eval_batch_size
        return self._resolve_batch_size()

    @staticmethod
    def _require_dataset(dataset: torch.utils.data.Dataset[Any] | None, split: str) -> torch.utils.data.Dataset[Any]:
        """Return *dataset*, raising if ``setup()`` has not built it yet."""
        if dataset is None:
            raise RuntimeError(f"{split} dataset was not built; call setup({split!r}) before requesting a dataloader.")
        return dataset

    def build_train_sampler(self, dataset: torch.utils.data.Dataset[Any]) -> torch.utils.data.Sampler[list[int]] | None:
        """Return a custom training batch sampler, or ``None`` to use the default sampling strategy.

        Override this hook to plug in a batch sampler such as
        :class:`~rfdetr.datasets.multi_source.WeightedMultiSourceBatchSampler` without reimplementing
        :meth:`train_dataloader`. When this returns a sampler, ``train_dataloader`` passes it as the
        DataLoader's ``batch_sampler`` and keeps every other DataLoader kwarg from the base configuration
        (``num_workers``, ``pin_memory``, ``persistent_workers``, ``prefetch_factor``, ``worker_init_fn``, and the
        training ``collate_fn``, which pads targets to ``TrainConfig.pad_targets_to``) — only the batching strategy
        changes. The default ``batch_size``/``shuffle``/
        ``drop_last``/small-dataset replacement-sampler logic and the :class:`GradAccumAlignedDataset`
        padding wrapper are all skipped in that case, since a batch sampler already fully owns which
        indices make up each batch and ``GradAccumAlignedDataset`` only pads a length that a custom batch
        sampler never consults.

        That skip transfers one responsibility to the sampler: keeping its epoch a whole number of
        gradient-accumulation windows. Padding is how the default path stops PTL firing the optimizer on a short
        final window (Lightning-AI/pytorch-lightning#19987), and it cannot reach a batch sampler. A returned
        sampler whose length is not a multiple of ``grad_accum_steps`` is warned about, not rejected;
        :class:`~rfdetr.datasets.multi_source.WeightedMultiSourceBatchSampler` takes
        ``batch_multiple=grad_accum_steps`` to satisfy it.

        A returned sampler is responsible for its own DDP sharding (for example via ``num_replicas``/
        ``rank`` constructor arguments), so a distributed run must be started with
        ``Trainer(use_distributed_sampler=False)``. Otherwise Lightning tries to rebuild the batch sampler
        around its own ``DistributedSampler`` and fails with a bare ``TypeError`` about missing ``__init__``
        arguments; :meth:`train_dataloader` raises a ``RuntimeError`` naming the fix before that happens.

        :meth:`train_dataloader` also stores the returned sampler on the public ``self.train_batch_sampler``
        attribute, and :meth:`RFDETRModelModule.on_train_epoch_start
        <rfdetr.training.module_model.RFDETRModelModule.on_train_epoch_start>` forwards the current epoch to
        it every epoch when it exposes ``set_epoch``. PTL never calls epoch hooks on a ``LightningDataModule``
        itself (only ``setup``/``teardown``/``on_exception``/``state_dict``/``prepare_data`` are forwarded), so
        without this bridge a sampler's seeded per-epoch reshuffle would silently stay fixed for the whole run.

        Args:
            dataset: The training dataset built by :meth:`setup`, i.e. ``self._dataset_train``.

        Returns:
            A batch sampler yielding lists of dataset indices, or ``None`` to use the default strategy.

        Example:
            Return a :class:`~rfdetr.datasets.multi_source.WeightedMultiSourceBatchSampler` from a subclass
            without reimplementing :meth:`train_dataloader`:

            .. code-block:: python

                class MultiSourceDataModule(RFDETRDataModule):
                    def build_train_sampler(self, dataset):
                        return WeightedMultiSourceBatchSampler.from_concat_dataset(
                            dataset,
                            weights=[0.6, 0.3, 0.1],
                            batch_size=self._resolve_batch_size(),
                        )
        """
        return None

    def _check_custom_sampler_owns_ddp(self, batch_sampler: torch.utils.data.Sampler[list[int]]) -> None:
        """Raise when Lightning would try to rebuild a custom batch sampler for distributed training.

        A batch sampler returned by :meth:`build_train_sampler` shards itself, so Lightning must be told to
        keep its hands off with ``Trainer(use_distributed_sampler=False)``. Without that flag Lightning
        re-instantiates the batch sampler with ``(sampler, batch_size, drop_last)`` to inject a
        ``DistributedSampler`` and surfaces only the resulting ``TypeError`` about missing ``__init__``
        arguments, which says nothing about the actual fix.

        Detection uses the public ``Trainer.distributed_sampler_kwargs`` property (a dict only for parallel
        strategies) together with the Lightning-internal accelerator connector. The internal flags are read
        defensively: when a Lightning version no longer exposes them, no error is raised and the user falls
        back to Lightning's own failure mode rather than a false alarm on a correct configuration.

        Args:
            batch_sampler: The sampler returned by :meth:`build_train_sampler`, used only for its class name.

        Raises:
            RuntimeError: If a distributed strategy is active and Lightning is still set to wrap samplers.
        """
        trainer = self.trainer
        if trainer is None:
            return
        if not isinstance(getattr(trainer, "distributed_sampler_kwargs", None), dict):
            return
        connector = getattr(trainer, "_accelerator_connector", None)
        if getattr(connector, "use_distributed_sampler", None) is not True:
            return
        if getattr(connector, "is_distributed", None) is not True:
            return
        raise RuntimeError(
            f"build_train_sampler() returned a custom batch sampler ({type(batch_sampler).__name__}), but the "
            "Trainer runs a distributed strategy with use_distributed_sampler=True. Lightning would try to "
            "rebuild that batch sampler around its own DistributedSampler and fail with a bare TypeError about "
            "missing __init__ arguments. Pass Trainer(use_distributed_sampler=False) and let the batch sampler "
            "shard itself (WeightedMultiSourceBatchSampler does this via num_replicas/rank, which default to the "
            "live torch.distributed process group)."
        )

    def _warn_on_unaligned_batch_sampler(self, batch_sampler: torch.utils.data.Sampler[list[int]]) -> None:
        """Warn when a custom batch sampler's epoch is not a whole number of gradient-accumulation windows.

        The default loader path keeps that invariant by padding the dataset with :class:`GradAccumAlignedDataset`, so
        ``drop_last=True`` becomes a no-op and PTL never fires the optimizer on a short final window
        (Lightning-AI/pytorch-lightning#19987). A batch sampler owns its own batches, so padding the dataset cannot
        reach it and the invariant has to be restored by the sampler itself.

        Only warns: a short final window under-scales one optimizer step per epoch, which is a real but survivable
        cost, and refusing to build the loader would break callers who accept it knowingly.

        Args:
            batch_sampler: The sampler returned by :meth:`build_train_sampler`. A sampler without ``__len__``
                (``TypeError``) or one whose ``__len__`` declares no length by raising ``NotImplementedError``
                (a common torch idiom for infinite/streaming samplers) reports no epoch length, so nothing can
                be checked and the call is a no-op.
        """
        # The effective count, not TrainConfig's: Lightning owns accumulation for detection and segmentation, so a
        # caller overriding accumulate_grad_batches on the Trainer would otherwise be checked against a stale number.
        grad_accum_steps = self._effective_grad_accum_steps()
        if grad_accum_steps < 2:
            return
        try:
            batches = len(batch_sampler)  # type: ignore[arg-type]
        except (TypeError, NotImplementedError):
            return
        if batches % grad_accum_steps == 0:
            return
        logger.warning(
            "build_train_sampler() returned %s yielding %d batches per epoch, which is not a multiple of "
            "grad_accum_steps=%d. The final accumulation window will be short (%d of %d micro-batches), so the last "
            "optimizer step of each epoch is under-scaled. WeightedMultiSourceBatchSampler accepts "
            "batch_multiple=%d to round its epoch down to a whole number of windows.",
            type(batch_sampler).__name__,
            batches,
            grad_accum_steps,
            batches % grad_accum_steps,
            grad_accum_steps,
            grad_accum_steps,
        )

    def _training_collate(self, collate: _Collate) -> _Collate:
        """Bind the resolved training backend to a picklable DataLoader collator.

        Args:
            collate: Collator with the configured padding and target packing policy.

        Returns:
            With ``TrainConfig.uint8_transfer``, a collator that brings a mixed uint8 and float batch to one float
            representation before calling *collate*; otherwise *collate* itself.
        """
        if self.train_config.uint8_transfer:
            return partial(_collate_transfer_images, collate=collate, gpu_postprocess=self._kornia_pipeline is not None)
        return collate

    def _webdataset_loader(
        self, dataset: WebDatasetDetection, *, batch_size: int, fixed_epoch: bool
    ) -> DataLoader[Any]:
        """Return the streaming loader for a WebDataset-backed split.

        The stream partitions its own samples across ranks and workers, without a sampler or a
        :class:`GradAccumAlignedDataset` wrapper. Training uses only full accumulation windows; evaluation
        drains whole shards. Both use the same collation and worker settings as the map-style loaders.

        Args:
            dataset: The streaming dataset to wrap.
            batch_size: Per-rank micro-batch size.
            fixed_epoch: Plan a fixed-length epoch and drop partial batches (training), rather than passing over
                every sample exactly once (evaluation).

        Returns:
            The streaming DataLoader.
        """
        world_size: int = getattr(self.trainer, "world_size", 1) if self.trainer else 1
        rank: int = getattr(self.trainer, "global_rank", 0) if self.trainer else 0
        loader = build_webdataset_loader(
            dataset,
            batch_size=batch_size,
            # fixed_epoch is only ever True for the training call (train_dataloader); eval loaders
            # (val/test/predict) must keep the real, unpadded targets -- see the comment on
            # self._collate_fn_train above.
            collate_fn=self._training_collate(self._collate_fn_train) if fixed_epoch else self._collate_fn,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers,
            prefetch_factor=self._prefetch_factor,
            worker_init_fn=_worker_init_fn,
            fixed_epoch=fixed_epoch,
            world_size=world_size,
            rank=rank,
            grad_accum_steps=self._effective_grad_accum_steps() if fixed_epoch else 1,
        )
        if fixed_epoch:
            # Reloaded workers start their counters at zero. Use the same epoch on every rank even when a
            # callback builds a loader on one rank. Main-process and persistent workers still count iterations.
            # Loaders built on one dataset share its generator, so seed a new one and leave the live loader's alone.
            shared = loader.generator
            assert shared is not None
            loader.generator = torch.Generator().manual_seed((shared.initial_seed() + self._training_epoch()) % (2**64))
        return loader

    def _training_epoch(self) -> int:
        """Return the epoch whose data Lightning is about to load."""
        if self.trainer is None:
            return 0
        # The completed count can lag at startup after resume. Lightning uses processed for sampler epochs.
        return cast(int, self.trainer.fit_loop.epoch_progress.current.processed)  # type: ignore[attr-defined]

    def _train_dataloader_for_grid(self) -> DataLoader[Any]:
        """Build a grid loader without advancing the live WebDataset stream."""
        dataset = self._dataset_train
        if isinstance(dataset, WebDatasetDetection):
            return self._webdataset_loader(copy(dataset), batch_size=self._resolve_batch_size(), fixed_epoch=True)
        return self.train_dataloader()

    def _effective_grad_accum_steps(self) -> int:
        """Return the accumulation count that owns optimizer stepping for this training route.

        Keypoint models accumulate manually from ``TrainConfig`` while Lightning owns accumulation for detection and
        segmentation, including caller overrides passed directly to ``Trainer``.

        Returns:
            The number of microbatches per optimizer step.
        """
        trainer = self.trainer
        if trainer is None or self.model_config.use_grouppose_keypoints:
            return self.train_config.grad_accum_steps
        return trainer.accumulate_grad_batches

    def train_dataloader(self) -> DataLoader[Any]:
        """Return the training DataLoader.

        Consults :meth:`build_train_sampler` first: when it returns a sampler, that sampler is used as the
        DataLoader's ``batch_sampler`` and the logic below is skipped entirely (see that method's docstring
        for exactly which kwargs still apply).

        Otherwise, on one process, uses a replacement sampler when the dataset is too small to fill
        ``_MIN_TRAIN_BATCHES`` effective batches (matching legacy behaviour in ``main.py``). In DDP, repeats short
        datasets through :class:`GradAccumAlignedDataset` so that Lightning can safely inject
        ``DistributedSampler`` without discarding the requested sample count. The wrapper also ensures the length is
        an exact multiple of ``effective_batch_size * world_size`` (workaround for
        https://github.com/Lightning-AI/pytorch-lightning/issues/19987).

        Returns:
            DataLoader for the training dataset. With ``TrainConfig.pack_targets=True`` (the default), its collated
            batches contain ``PackedTargets`` for losslessly packable target batches. With
            ``TrainConfig.pad_targets_to`` set, every target is padded to that row count before packing, so a
            batch always packs (every sample already shares one shape) and every packed shape is fixed too.

        Raises:
            RuntimeError: If :meth:`build_train_sampler` returns a sampler while Lightning is still set to wrap
                samplers for a distributed strategy; see :meth:`_check_custom_sampler_owns_ddp`.
        """
        dataset: torch.utils.data.Dataset[Any] = self._require_dataset(self._dataset_train, "fit")
        num_workers = self._num_workers

        custom_batch_sampler = self.build_train_sampler(dataset)
        self.train_batch_sampler = custom_batch_sampler
        if custom_batch_sampler is not None:
            self._check_custom_sampler_owns_ddp(custom_batch_sampler)
            self._warn_on_unaligned_batch_sampler(custom_batch_sampler)
            # On resume, workers can prefetch before on_train_epoch_start forwards the epoch to the sampler.
            set_epoch = getattr(custom_batch_sampler, "set_epoch", None)
            if callable(set_epoch) and self.trainer is not None:
                set_epoch(self._training_epoch())
            return DataLoader(
                dataset,
                batch_sampler=custom_batch_sampler,
                collate_fn=self._training_collate(self._collate_fn_train),
                num_workers=num_workers,
                pin_memory=self._pin_memory,
                persistent_workers=self._persistent_workers,
                prefetch_factor=self._prefetch_factor,
                worker_init_fn=_worker_init_fn,
            )

        batch_size = self._resolve_batch_size()
        if isinstance(dataset, WebDatasetDetection):
            return self._webdataset_loader(dataset, batch_size=batch_size, fixed_epoch=True)
        effective_batch_size = batch_size * self._effective_grad_accum_steps()

        world_size: int = getattr(self.trainer, "world_size", 1) if self.trainer else 1
        dataset_length = len(dataset)  # type: ignore[arg-type]
        minimum_length_per_process = effective_batch_size * _MIN_TRAIN_BATCHES
        if dataset_length < minimum_length_per_process and world_size == 1:
            logger.info(
                "Training with uniform sampler because dataset is too small: %d < %d",
                dataset_length,
                minimum_length_per_process,
            )
            sampler = torch.utils.data.RandomSampler(
                dataset,  # type: ignore[arg-type]
                replacement=True,
                num_samples=minimum_length_per_process,
            )
            return DataLoader(
                dataset,
                batch_size=batch_size,
                sampler=sampler,
                collate_fn=self._training_collate(self._collate_fn_train),
                num_workers=num_workers,
                pin_memory=self._pin_memory,
                persistent_workers=self._persistent_workers,
                prefetch_factor=self._prefetch_factor,
                worker_init_fn=_worker_init_fn,
            )

        minimum_distributed_length = minimum_length_per_process * world_size
        minimum_length: int | None = None
        if world_size > 1 and dataset_length < minimum_distributed_length:
            logger.info(
                "Repeating training samples because dataset is too small for DDP: %d < %d",
                dataset_length,
                minimum_distributed_length,
            )
            minimum_length = minimum_distributed_length

        # Pad the dataset to a multiple of effective_batch_size * world_size so
        # that drop_last=True below becomes a true no-op and PTL never fires the
        # optimizer on a partial accumulation window.
        # See https://github.com/Lightning-AI/pytorch-lightning/issues/19987
        aligned_dataset = GradAccumAlignedDataset(
            dataset,
            effective_batch_size,
            world_size,
            minimum_length=minimum_length,
        )

        return DataLoader(
            aligned_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,  # no-op after alignment, but keeps intent explicit
            collate_fn=self._training_collate(self._collate_fn_train),
            num_workers=num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers,
            prefetch_factor=self._prefetch_factor,
            worker_init_fn=_worker_init_fn,
        )

    def _eval_sampler(
        self, dataset: torch.utils.data.Dataset[Any], *, predicting: bool = False
    ) -> torch.utils.data.Sampler[int]:
        """Return the sampler of a validation, test or predict loader.

        Lightning swaps a sequential sampler for a non-shuffling ``DistributedSampler`` under DDP, unless the Trainer
        runs with ``use_distributed_sampler=False`` (the setting a custom training batch sampler needs). The flag is
        Trainer-wide, so without this every rank would then evaluate the whole split, and the rank merge would count
        each class's ground truth once per rank. This returns the sampler Lightning would have injected in that case.
        The internal flag is read defensively, like :meth:`_check_custom_sampler_owns_ddp`: when a Lightning version no
        longer exposes it, the sequential sampler is kept.

        Args:
            dataset: The evaluation dataset.
            predicting: Whether the loader is for prediction. ``DistributedSampler`` repeats samples so that every rank
                gets as many, and ``COCOEvalCallback`` drops those repeats from the metrics. Nothing drops them from
                predictions, so prediction takes Lightning's ``UnrepeatedDistributedSampler``, whose shards may differ
                in length by one.

        Returns:
            A non-shuffling distributed sampler that keeps every sample when the run is distributed and Lightning
            injects no sampler, otherwise a ``SequentialSampler``.
        """
        trainer = self.trainer
        sampler_kwargs = getattr(trainer, "distributed_sampler_kwargs", None) if trainer is not None else None
        connector = getattr(trainer, "_accelerator_connector", None)
        if (
            isinstance(sampler_kwargs, dict)
            and sampler_kwargs.get("num_replicas", 1) > 1
            and getattr(connector, "use_distributed_sampler", None) is False
        ):
            sampler_class = UnrepeatedDistributedSampler if predicting else torch.utils.data.DistributedSampler
            return sampler_class(
                dataset,
                num_replicas=sampler_kwargs["num_replicas"],
                rank=sampler_kwargs["rank"],
                shuffle=False,
                drop_last=False,
            )
        return torch.utils.data.SequentialSampler(dataset)  # type: ignore[arg-type]

    def val_dataloader(self) -> DataLoader[Any]:
        """Return the validation DataLoader.

        Returns:
            DataLoader for the validation dataset with sequential sampling, sharded across ranks as described in
            :meth:`_eval_sampler`. With ``TrainConfig.pack_targets=True`` (the default), its collated batches contain
            ``PackedTargets`` for losslessly packable target batches.
        """
        dataset = self._require_dataset(self._dataset_val, "validate")
        if isinstance(dataset, WebDatasetDetection):
            return self._webdataset_loader(dataset, batch_size=self._resolve_eval_batch_size(), fixed_epoch=False)
        return DataLoader(
            dataset,
            batch_size=self._resolve_eval_batch_size(),
            sampler=self._eval_sampler(dataset),
            drop_last=False,
            collate_fn=self._collate_fn,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers,
            prefetch_factor=self._prefetch_factor,
            worker_init_fn=_worker_init_fn,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        """Return the test DataLoader.

        Returns:
            DataLoader for the test dataset with sequential sampling, sharded across ranks as described in
            :meth:`_eval_sampler`. With ``TrainConfig.pack_targets=True`` (the default), its collated batches contain
            ``PackedTargets`` for losslessly packable target batches.
        """
        dataset = self._require_dataset(self._dataset_test, "test")
        if isinstance(dataset, WebDatasetDetection):
            return self._webdataset_loader(dataset, batch_size=self._resolve_eval_batch_size(), fixed_epoch=False)
        return DataLoader(
            dataset,
            batch_size=self._resolve_eval_batch_size(),
            sampler=self._eval_sampler(dataset),
            drop_last=False,
            collate_fn=self._collate_fn,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers,
            prefetch_factor=self._prefetch_factor,
            worker_init_fn=_worker_init_fn,
        )

    def predict_dataloader(self) -> DataLoader[Any]:
        """Return the predict DataLoader (reuses the validation dataset, no augmentation).

        Returns:
            DataLoader for the validation dataset with sequential sampling, sharded across ranks without repeating any
            sample, as described in :meth:`_eval_sampler`. With ``TrainConfig.pack_targets=True`` (the default), its
            collated batches contain ``PackedTargets`` for losslessly packable target batches.
        """
        dataset = self._require_dataset(self._dataset_val, "predict")
        if isinstance(dataset, WebDatasetDetection):
            return self._webdataset_loader(dataset, batch_size=self._resolve_eval_batch_size(), fixed_epoch=False)
        return DataLoader(
            dataset,
            batch_size=self._resolve_eval_batch_size(),
            sampler=self._eval_sampler(dataset, predicting=True),
            drop_last=False,
            collate_fn=self._collate_fn,
            num_workers=self._num_workers,
            pin_memory=self._pin_memory,
            persistent_workers=self._persistent_workers,
            prefetch_factor=self._prefetch_factor,
            worker_init_fn=_worker_init_fn,
        )

    def _show_samples(
        self,
        count: int,
        split: Literal["train", "val", "test"] = "train",
        *,
        columns: int = 3,
        figure_size: tuple[float, float] | None = None,
    ) -> "Figure":
        """Build a private diagnostic figure for transformed dataset samples.

        Samples the dataset after RF-DETR dataset transforms, so boxes and
        keypoints match the model input tensors rather than raw annotation JSON.

        Args:
            count: Maximum number of samples to render.
            split: Dataset split to visualize.
            columns: Number of subplot columns.
            figure_size: Optional Matplotlib figure size ``(width, height)`` in
                inches. When omitted, the size is derived from the grid shape.

        Returns:
            Matplotlib figure containing the annotated sample grid. When the
            dataset includes instance masks, they are rendered as coloured
            overlays before bounding boxes and labels.

        Raises:
            ValueError: If ``count`` or ``columns`` is not positive.

        Example:
            >>> # dm = RFDETRDataModule(model_config, train_config)
            >>> # figure = dm._show_samples(3, split="train")
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            import supervision as sv
        except ImportError as err:
            raise ImportError(
                "RFDETRDataModule._show_samples() requires visualization dependencies. "
                "Install them with `pip install 'rfdetr[visual]'`."
            ) from err

        from rfdetr.datasets.save_grids import denormalize_for_display
        from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy

        if count <= 0:
            raise ValueError(f"count must be positive, got {count}.")
        if columns <= 0:
            raise ValueError(f"columns must be positive, got {columns}.")
        if figure_size is not None:
            if len(figure_size) != 2:
                raise ValueError(f"figure_size must contain two values, got {figure_size}.")
            if figure_size[0] <= 0 or figure_size[1] <= 0:
                raise ValueError(f"figure_size values must be positive, got {figure_size}.")

        dataset = self._get_dataset_for_visualization(split)
        if dataset is None:
            raise RuntimeError(f"Could not build dataset split {split!r} for visualization.")
        if isinstance(dataset, WebDatasetDetection):
            # The grid indexes the dataset directly, which a shard stream cannot serve.
            raise TypeError(
                "Sample grids need a map-style dataset, and dataset_file='webdataset' streams shards instead. "
                "Point dataset_dir at the loose files the shards were packed from to visualize this split."
            )

        dataset_length = len(dataset)  # type: ignore[arg-type]
        rows = max(1, (min(count, dataset_length) + columns - 1) // columns)
        figure, axes = plt.subplots(rows, columns, figsize=figure_size or (5 * columns, 5 * rows))
        axes_array = np.asarray(axes, dtype=object).reshape(-1)
        for axis in axes_array:
            axis.axis("off")

        class_names = self.class_names
        for axis, sample_index in zip(axes_array, range(min(count, dataset_length)), strict=False):
            image_tensor, target = dataset[sample_index]
            image_path = self._source_image_path(dataset, target)
            scene = denormalize_for_display(image_tensor)

            size = target.get("size")
            if isinstance(size, torch.Tensor):
                height, width = int(size[0]), int(size[1])
            else:
                height, width = int(image_tensor.shape[-2]), int(image_tensor.shape[-1])

            boxes = target.get("boxes", torch.zeros((0, 4), dtype=torch.float32))
            labels = target.get("labels", torch.zeros((0,), dtype=torch.int64))
            if boxes.numel() > 0:
                scale = torch.tensor([width, height, width, height], dtype=torch.float32)
                xyxy = box_cxcywh_to_xyxy(boxes.detach().cpu()) * scale
                class_ids = labels.detach().cpu().numpy().astype(int)
                masks_tensor = target.get("masks")
                mask_array = (
                    masks_tensor.detach().cpu().numpy()
                    if masks_tensor is not None and masks_tensor.numel() > 0
                    else None
                )
                detections = sv.Detections(xyxy=xyxy.numpy().astype(np.float32), class_id=class_ids, mask=mask_array)
                labels_text = [
                    class_names[class_id] if class_names is not None and class_id < len(class_names) else str(class_id)
                    for class_id in class_ids
                ]
                if mask_array is not None:
                    scene = sv.MaskAnnotator().annotate(scene=scene, detections=detections)
                scene = sv.BoxAnnotator(thickness=1).annotate(scene=scene, detections=detections)
                # LabelAnnotator.annotate() is typed as PIL-only, but its @ensure_cv2_image_for_class_method
                # decorator accepts and returns ndarray at runtime too (see its docstring).
                label_annotator = sv.LabelAnnotator(text_scale=0.4, text_padding=2)
                scene = cast(
                    np.ndarray[Any, np.dtype[Any]],
                    label_annotator.annotate(
                        scene=cast(Any, scene),
                        detections=detections,
                        labels=labels_text,
                    ),
                )

            keypoints = target.get("keypoints")
            if keypoints is not None and keypoints.numel() > 0:
                keypoints_array = keypoints.detach().cpu().numpy().astype(np.float32)
                keypoint_xy = keypoints_array[..., :2] * np.asarray([width, height], dtype=np.float32)
                keypoint_visibility = keypoints_array[..., 2] > 0
                key_points = sv.KeyPoints(
                    xy=keypoint_xy,
                    keypoint_confidence=keypoint_visibility.astype(np.float32),
                    class_id=labels.detach().cpu().numpy().astype(int),
                    visible=keypoint_visibility,
                    data={"visible": keypoint_visibility},
                )
                scene = sv.VertexAnnotator(radius=3).annotate(scene=scene, key_points=key_points)

            axis.imshow(scene)
            title = image_path.name if image_path is not None else f"{split}[{sample_index}]"
            axis.set_title(self._ellipsize_sample_title(title), fontsize=10)
            axis.axis("off")

        figure.tight_layout()
        return figure

    @staticmethod
    def _ellipsize_sample_title(title: str, max_length: int = 48) -> str:
        """Shorten long sample titles so subplot grids do not overflow.

        Args:
            title: Raw title text, usually an image file name.
            max_length: Maximum returned character count including the ellipsis.

        Returns:
            Original title when it already fits, otherwise a middle-ellipsized
            string that preserves the start and file suffix.
        """
        if len(title) <= max_length:
            return title
        if max_length <= 3:
            return "." * max_length
        keep_left = max(1, (max_length - 3) // 2)
        keep_right = max_length - 3 - keep_left
        return f"{title[:keep_left]}...{title[-keep_right:]}"

    def _get_dataset_for_visualization(
        self, split: Literal["train", "val", "test"]
    ) -> torch.utils.data.Dataset[Any] | None:
        """Return a built dataset split for private visualization."""
        if split == "train":
            self.setup("fit")
            return self._dataset_train
        if split == "val":
            self.setup("validate")
            return self._dataset_val
        if split == "test":
            self.setup("test")
            return self._dataset_test
        raise ValueError(f"Unsupported split {split!r}.")

    @staticmethod
    def _source_image_path(dataset: torch.utils.data.Dataset[Any], target: dict[str, Any]) -> Path | None:
        """Return the path of the image a sample was read from, for COCO-style datasets.

        The image id is taken from the sample's target, not looked up from the requested index: a dataset built with
        ``skip_unreadable`` returns a later sample in place of an unreadable one, and only the target names the image
        actually returned.

        Args:
            dataset: Dataset the sample was read from.
            target: The sample's target, as the dataset returned it.

        Returns:
            The image path, or ``None`` when the dataset has no ``root`` and COCO API to resolve it, as a multi-source
            dataset does not, or the target carries no ``image_id``.
        """
        image_id = target.get("image_id")
        if (
            image_id is None
            or (root := getattr(dataset, "root", None)) is None
            or (coco := getattr(dataset, "coco", None)) is None
        ):
            return None
        file_name = cast(str, coco.loadImgs(int(image_id))[0]["file_name"])
        return Path(root) / file_name

    def _setup_kornia_pipeline(self) -> None:
        """Build the Kornia pipeline for ``self._resolved_augmentation_backend``.

        ``TV`` and ``ALBU`` are no-ops.  ``KORNIA`` validates that kornia is installed then builds the pipeline on
        whatever device the batch arrives on.

        The pipeline holds only the GPU entries of the aug_config: geometric entries that rotate, shear or displace
        corners run on the CPU before the resize instead (roboflow/rf-detr#1769) — the dataset builders apply them
        there via :func:`rfdetr.datasets.kornia_transforms.split_aug_config_for_gpu` — because applying them on the
        GPU after the square resize would produce shapes no camera produces. Pure-scale and ``translate_percent``
        ``Affine`` entries stay here; a ``translate_px`` entry runs on the CPU before the resize instead, because a
        whole-pixel offset is in source-image pixels there and resized-image pixels here.

        ``self._resolved_augmentation_backend`` (set by :meth:`setup` just before this call) is the concrete backend
        returned by :func:`rfdetr.datasets.kornia_transforms.resolve_augmentation_backend`.
        """
        from rfdetr.datasets.kornia_transforms import is_gpu_postprocess

        resolved = self._resolved_augmentation_backend
        if resolved is None or not is_gpu_postprocess(resolved):
            return

        if not AugmentationBackend.KORNIA._is_available():
            raise ImportError("Kornia augmentation requires kornia. Install with: pip install 'rfdetr[augment]'")

        from rfdetr.datasets.kornia_transforms import (
            build_kornia_pipeline,
            build_normalize,
            split_aug_config_for_gpu,
        )

        pipeline_kwargs: dict[str, Any] = {"with_masks": True}
        if self.model_config.use_grouppose_keypoints:
            pipeline_kwargs.update(
                include_keypoints=True, with_keypoints=True, keypoint_flip_pairs=self.train_config.keypoint_flip_pairs
            )
        aug_config = self.train_config.aug_config if self.train_config.aug_config is not None else AUG_CONFIG
        _, gpu_aug_config = split_aug_config_for_gpu(aug_config)
        self._kornia_pipeline = build_kornia_pipeline(
            gpu_aug_config,
            self.model_config.resolution,
            **pipeline_kwargs,
        )
        # Cycle the RGB statistics over the model's channels, as the CPU ``Normalize`` transform does.
        num_channels = self.model_config.num_channels
        self._kornia_normalize = build_normalize(
            mean=cycle_channel_stats(IMAGENET_MEAN, num_channels),
            std=cycle_channel_stats(IMAGENET_STD, num_channels),
        )
        logger.info("Kornia augmentation pipeline built (resolved=%s)", resolved)

    def on_after_batch_transfer(self, batch: tuple[Any, Any], dataloader_idx: int) -> tuple[Any, Any]:
        """Apply Kornia GPU augmentation after the batch is transferred to device.

        When ``_kornia_pipeline`` is set and the trainer is in training mode, augmentation and normalization are applied
        on the GPU.  Validation and test batches pass through unchanged.

        The pipeline carries the ``NestedTensor`` padding mask with every batch, so geometric transforms keep valid
        image regions and padding aligned. Segmentation batches concatenate their instance masks before that final
        padding-mask channel, then split it back out before target unpacking.

        Args:
            batch: Tuple of ``(NestedTensor, list[dict])`` already on device.
            dataloader_idx: Index of the current dataloader.

        Returns:
            The (possibly augmented) batch.
        """
        kornia_pipeline = self._kornia_pipeline
        kornia_normalize = self._kornia_normalize
        if self.trainer is None or not self.trainer.training or kornia_pipeline is None or kornia_normalize is None:
            return batch

        from rfdetr.datasets.kornia_transforms import (
            collate_boxes,
            collate_keypoints,
            collate_masks,
            keypoint_horizontal_flip_mask,
            unpack_boxes,
        )
        from rfdetr.utilities.tensors import NestedTensor

        samples, targets = batch
        img = samples.tensors  # [B, C, H, W]
        # Move Kornia modules to the batch device (no-op if already there).
        # nn.Module.to() is in-place; no reassignment needed.
        kornia_pipeline.to(img.device)
        kornia_normalize.to(img.device)
        boxes_padded, valid = collate_boxes(targets, img.device)
        # Kornia's geometric kernels use pixel-index coordinates (a horizontal flip maps x to width - 1 - x), while
        # RF-DETR boxes and keypoints use continuous coordinates (width - x), as the CPU transforms do. Shift boxes
        # for every model, including detection and segmentation, then shift back before unpack_boxes clips edges.
        boxes_padded = boxes_padded - 0.5
        points_padded = visibility = None
        if self.model_config.use_grouppose_keypoints:
            points_padded, visibility = collate_keypoints(targets, img.device, valid.shape[1])
            points_padded = points_padded - 0.5
        # Kornia's keypoint transformer cannot reshape a [B, 0, 2] input.
        # Carry one disposable point through an all-empty batch; target unpacking
        # below ignores it because every image has zero valid boxes.
        empty_keypoint_batch = points_padded is not None and points_padded.shape[1] == 0
        if empty_keypoint_batch:
            points_padded = img.new_zeros(img.shape[0], 1, 2)
        padding_mask = samples.mask
        if padding_mask is None:
            padding_mask = torch.zeros(img.shape[0], *img.shape[-2:], dtype=torch.bool, device=img.device)
        padding_masks = padding_mask.unsqueeze(1).to(torch.float32)

        # Instance masks (segmentation only) ride in front of the padding mask, so the padding mask is always the last
        # auxiliary channel and every model shares one pipeline call.
        masks_aug: torch.Tensor | None = None
        auxiliary_masks = padding_masks
        if self.model_config.segmentation_head:
            image_height, image_width = img.shape[-2:]
            masks_padded = collate_masks(
                targets, img.device, n_max=valid.shape[1], image_height=image_height, image_width=image_width
            )
            auxiliary_masks = torch.cat((masks_padded, padding_masks), dim=1)
        pipeline_inputs = [img, boxes_padded, auxiliary_masks]
        if points_padded is not None:
            pipeline_inputs.append(points_padded)
        img_aug, boxes_aug, auxiliary_masks_aug, *points_out = kornia_pipeline(*pipeline_inputs)
        points_aug = points_out[0] if points_out and not empty_keypoint_batch else None
        if self.model_config.segmentation_head:
            masks_aug = auxiliary_masks_aug[:, : valid.shape[1]]
        padding_mask_aug = auxiliary_masks_aug[:, -1] > 0.5
        boxes_aug = boxes_aug + 0.5
        if points_aug is not None:
            points_aug = points_aug + 0.5
        img_aug = kornia_normalize(img_aug)
        aug_height, aug_width = img_aug.shape[-2:]
        targets = unpack_boxes(
            boxes_aug,
            valid,
            targets,
            aug_height,
            aug_width,
            masks_aug=masks_aug,
            keypoints_aug=points_aug,
            keypoint_visibility=visibility,
            keypoint_flip_pairs=self.train_config.keypoint_flip_pairs,
            keypoint_flip_mask=keypoint_horizontal_flip_mask(kornia_pipeline, img.shape[0], img.device)
            if points_aug is not None
            else None,
        )

        height, width = img_aug.shape[-2:]
        for target in targets:
            boxes = target["boxes"]
            if boxes.numel() == 0:
                continue
            scale = boxes.new_tensor([width, height, width, height])
            target["boxes"] = box_xyxy_to_cxcywh(boxes) / scale
        if self.model_config.use_grouppose_keypoints:
            for target in targets:
                keypoints = target["keypoints"].clone()
                keypoints[..., 0] /= width
                keypoints[..., 1] /= height
                target["keypoints"] = keypoints
        batch = (NestedTensor(img_aug, padding_mask_aug), targets)
        return batch

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def class_names(self) -> list[str] | None:
        """Return class names from the first split with category information (train, validation, then test).

        Names are indexed by label, with an empty string for unused slots. The labels of a COCO dataset without
        remapping are its category IDs; IDs above ``num_classes`` have no slot in the model head and are left out.

        Returns:
            Class names, or ``None`` if no split provides category information.
        """
        return self._dataset_label_space(within_head=True)[0]

    def _dataset_label_space(self, *, within_head: bool = False) -> tuple[list[str] | None, bool]:
        """Return the dataset's class names together with whether its labels are remapped category ids.

        Both answers come from the same dataset — the first of train, val and test that carries category information —
        because they are only meaningful together: the names are indexed by label, which is a contiguous index when the
        dataset remaps its category ids (a Roboflow COCO export, or a webdataset packed with
        ``category_ids="remap"``), and the category id itself when it does not.
        :func:`_check_class_names_match_dataset` compares only the former, so it needs to know which of the two it was
        handed.

        Args:
            within_head: Leave out raw COCO category ids above ``num_classes``, so one large unused id does not make the
                list that long. :meth:`~rfdetr.detr.RFDETR.evaluate` needs them, to report a dataset with more labels
                than the model.

        Returns:
            The class names of that dataset, or ``None`` when none exposes any, and whether its labels are remapped.
        """
        for dataset in (self._dataset_train, self._dataset_val, self._dataset_test):
            if dataset is None:
                continue
            # A webdataset stream carries its own label-indexed names, read from its shard index; the
            # COCO-object path below stays the route for every map-style dataset.
            if isinstance(dataset, WebDatasetDetection):
                own_names = dataset.class_names
                if own_names:
                    return own_names, dataset.index.category_ids == "remap"
            coco = getattr(dataset, "coco", None)
            if coco is not None and hasattr(coco, "cats"):
                label2cat = getattr(dataset, "label2cat", None)
                if label2cat is None:
                    label2cat = getattr(coco, "label2cat", None)
                if isinstance(label2cat, dict) and label2cat:
                    max_label = max(label2cat)
                    names = [""] * (max_label + 1)
                    for label, category_id in sorted(label2cat.items()):
                        category = coco.cats.get(category_id)
                        if category is not None:
                            names[label] = category["name"]
                    # A label2cat mapping is what remapping produces: the label is the index, the category id the value.
                    return names, True
                # Raw labels index logits directly. Negative metadata IDs have no slot in the head.
                last_label = self.model_config.num_classes if within_head else math.inf
                categories = (
                    {"id": category_id, "name": category["name"]}
                    for category_id, category in coco.cats.items()
                    if 0 <= int(category_id) <= last_label
                )
                return category_names_by_label(categories, None), False
        return None, False

    def transfer_batch_to_device(
        self, batch: tuple[Any, Any], device: torch.device, dataloader_idx: int
    ) -> tuple[Any, Any]:
        """Move a ``(NestedTensor, targets)`` batch to *device*.

        PTL's default iterates tuple elements and calls ``.to(device)``; that works for plain tensors but
        ``NestedTensor`` must be moved explicitly. With ``TrainConfig.uint8_transfer=True`` this hook also converts
        uint8 images to float32, normalizes them and refills the padding with zeros (on the Kornia path it only scales
        them to ``[0, 1]``, and :meth:`on_after_batch_transfer` normalizes), so a subclass that overrides it must call
        ``super()``.

        Args:
            batch: Tuple of ``NestedTensor`` samples and targets that are either a collated ``PackedTargets`` object
                or an unpacked tuple of target dicts. Packed targets are materialized to a plain list of dicts after
                transfer.
            device: Target device.
            dataloader_idx: Index of the dataloader providing this batch.

        Returns:
            Batch with all tensors on ``device``.
        """
        samples, targets = batch
        non_blocking = device.type == "cuda"
        samples = samples.to(device, non_blocking=non_blocking)
        if self.train_config.uint8_transfer and samples.tensors.dtype == torch.uint8:
            if self._kornia_pipeline is not None:
                # Kornia consumes unnormalized [0, 1] pixels before its own augmentation and normalization.
                samples.tensors = samples.tensors.float().mul_(1.0 / 255)
            else:
                channels = samples.tensors.shape[1]
                affine = self._uint8_affine
                if affine is None or affine[0].device != samples.tensors.device or affine[0].shape[0] != channels:
                    mean = torch.tensor(cycle_channel_stats(IMAGENET_MEAN, channels), dtype=torch.float32).view(
                        -1, 1, 1
                    )
                    std = torch.tensor(cycle_channel_stats(IMAGENET_STD, channels), dtype=torch.float32).view(-1, 1, 1)
                    affine = ((-mean / std).to(device), (1 / (255 * std)).to(device))
                    self._uint8_affine = affine
                # Cast and normalize in one elementwise kernel. Restore the old collator's normalized zero padding.
                samples.tensors = torch.addcmul(affine[0], samples.tensors, affine[1])
                if not samples.no_padding and samples.mask is not None:
                    samples.tensors.masked_fill_(samples.mask[:, None], 0)
        if isinstance(targets, PackedTargets):
            # Materialise directly on the destination so the packed and per-sample copies of a large field such as
            # segmentation masks never coexist there. Each returned tensor owns its storage, matching the unpacked path.
            targets = targets.to_list(device, non_blocking=non_blocking)
        else:
            targets = [{k: v.to(device, non_blocking=non_blocking) for k, v in t.items()} for t in targets]
        return samples, targets
