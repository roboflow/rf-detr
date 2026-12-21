# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""COCOEvalCallback — torchmetrics-based mAP and F1 evaluation."""

from __future__ import annotations

import contextlib
import importlib
import io
import logging
import numbers
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
from pytorch_lightning import Callback
from torch import Tensor
from torch.utils.data import DistributedSampler

from rfdetr.config import CocoEvalBackend
from rfdetr.datasets import get_coco_api_from_dataset
from rfdetr.datasets.coco import CrowdRegion, convert_coco_poly_to_mask, crowd_regions_from_coco
from rfdetr.evaluation.f1_sweep import sweep_confidence_thresholds
from rfdetr.evaluation.keypoint_oks import (
    DEFAULT_KEYPOINT_MAX_DETS,
    MetricKeypointOKS,
    OKSKey,
)
from rfdetr.evaluation.matching import (
    build_matching_data,
    distributed_merge_matching_data,
    init_matching_accumulator,
    merge_matching_data,
    resize_masks_nearest,
)
from rfdetr.training.coco_map import OnePassCocoMeanAveragePrecision
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from rfdetr.utilities.console import (
    _IS_RICH_AVAILABLE,
    _get_rich_console,
    _has_progress_bar,
    _render_overall_merged,
    _render_summary_tables,
)
from rfdetr.utilities.distributed import is_dist_avail_and_initialized, is_main_process
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def _warn_missing_rich_once(warning_emitted: bool) -> bool:
    """Warn once when metric table rendering is skipped because Rich is unavailable.

    Args:
        warning_emitted: Whether this warning has already been emitted.

    Returns:
        Always ``True``; caller assigns back to suppress future warnings.
    """
    if warning_emitted:
        return True
    logger.warning("Rich is not installed; skipping metric table rendering. Install `rich` to enable tables.")
    return True


def _get_ema_inner_module(ema_cb: Any) -> Any:
    """Return the inner ``nn.Module`` wrapped by an EMA callback.

    ``RFDETREMACallback._average_model`` is a private attribute holding a ``torch.optim.swa_utils.AveragedModel``
    (which exposes the actual module on ``.module``).  This helper centralises the access so that consumers degrade
    gracefully when the EMA model has not yet been initialised — preferable to reaching through two layers of
    private attributes at every call site.

    Args:
        ema_cb: EMA callback instance (or ``None``).

    Returns:
        The inner module wrapped by ``AveragedModel``, or ``None`` when no EMA model is available.
    """
    if ema_cb is None:
        return None
    averaged = getattr(ema_cb, "_average_model", None)
    if averaged is None:
        return None
    return getattr(averaged, "module", averaged)


def _is_running_in_notebook() -> bool:
    """Return whether an active IPython shell is available."""
    with contextlib.suppress(ImportError):
        ipython = importlib.import_module("IPython")
        get_ipython = cast(Callable[[], Any], getattr(ipython, "get_ipython"))
        return get_ipython() is not None
    return False


#: Datamodule attribute holding each split's dataset. An unknown split (anything but these three) falls back to
#: trying all three in this order, which is what the keypoint metric needs for its ``val_ema`` pseudo-split.
_SPLIT_DATASET_ATTRS: dict[str, tuple[str, ...]] = {
    "train": ("_dataset_train",),
    "val": ("_dataset_val",),
    "test": ("_dataset_test",),
}


def _split_coco_api(trainer: Any, split: str) -> Any | None:
    """Resolve the COCO API behind an evaluation *split*'s dataset on the trainer's datamodule.

    Shared by the crowd-region lookup and the keypoint OKS metric, which both need the annotation file the split was
    built from and both reach it through the datamodule's per-split dataset attribute.

    Args:
        trainer: The PTL Trainer (provides access to the datamodule).
        split: ``"train"``, ``"val"``, ``"test"``, or a ``"_ema"``-suffixed variant of one of them. Any other value
            resolves against whichever split's dataset is available first.

    Returns:
        The split's pycocotools-style ``COCO`` object, or ``None`` when there is no datamodule, no dataset for the
        split, or the dataset carries no COCO API (a webdataset stream, for instance).
    """
    datamodule = getattr(trainer, "datamodule", None)
    if datamodule is None:
        return None
    attrs = _SPLIT_DATASET_ATTRS.get(split.removesuffix("_ema"), ("_dataset_val", "_dataset_test", "_dataset_train"))
    for attr in attrs:
        dataset = getattr(datamodule, attr, None)
        if dataset is None:
            continue
        coco_api = get_coco_api_from_dataset(dataset)
        if coco_api is not None:
            return coco_api
    return None


def _place_on_canvas(masks: Tensor, content_size: tuple[int, int], canvas_size: tuple[int, int]) -> Tensor:
    """Lay full-image masks onto a padded batch canvas the way the collator laid out the image they belong to.

    The collator pads each image on the bottom and right, so the image content occupies the top-left
    ``content_size`` of the canvas. Masks decoded at any resolution over the whole image are resized to that content
    size and zero-padded to the canvas. Masks are returned unchanged when the content fills the canvas, as for an
    unpadded image, or does not fit inside it, which no collated batch produces.

    Args:
        masks: Boolean masks ``[N, H, W]`` covering the whole image at any resolution.
        content_size: ``(height, width)`` of the image content inside the canvas.
        canvas_size: ``(height, width)`` of the padded canvas.

    Returns:
        Boolean masks ``[N, *canvas_size]``, or ``masks`` itself when ``content_size`` is not smaller than
        ``canvas_size``.

    Examples:
        >>> import torch
        >>> placed = _place_on_canvas(torch.ones(1, 4, 4, dtype=torch.bool), (2, 2), (3, 4))
        >>> placed.int()[0].tolist()
        [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    """
    content_height, content_width = content_size
    if content_size == canvas_size or content_height > canvas_size[0] or content_width > canvas_size[1]:
        return masks
    placed = masks.new_zeros((masks.shape[0], *canvas_size))
    placed[:, :content_height, :content_width] = resize_masks_nearest(masks, content_size)
    return placed


class COCOEvalCallback(Callback):
    """Validation callback that computes mAP (via torchmetrics) and macro-F1.

    Accumulates predictions and targets across validation batches, then at epoch end computes:

    - ``val/mAP_50_95``, ``val/mAP_50``, ``val/mAP_75``, ``val/mAR`` using
      ``torchmetrics.detection.MeanAveragePrecision``.
    - Per-class ``val/AP/<name>`` when class names are available.
    - ``val/F1``, ``val/precision``, ``val/recall`` from a confidence-threshold
      sweep over compact per-class matching data (DDP-safe).

    For segmentation models (``segmentation=True``) additional metrics ``val/segm_mAP_50_95`` and ``val/segm_mAP_50``
    are logged.

    In mAP, crowd regions (``iscrowd=1``) are scored as in pycocotools: a detection on one is ignored, not counted as a
    false positive. ``ConvertCoco`` drops them from the dataset targets so training never matches them; for validation
    and test the callback reads them back from the split's COCO API (by ``image_id``) and appends them to the metric
    ground truth as ``iscrowd=1`` rows. The macro-F1 sweep sees the same rows but matches them by union IoU, so it
    ignores a detection only when its IoU with the crowd is at least 0.5. Datasets without a COCO API (webdataset
    shards) get no crowd rows. Train-split metrics (``compute_train_metrics``) are computed on augmented images, where
    annotation-file geometry no longer applies, and get none either.

    Args:
        max_dets: Maximum detections per image passed to
            ``MeanAveragePrecision``. Defaults to :data:`~rfdetr.evaluation.keypoint_oks.DEFAULT_KEYPOINT_MAX_DETS`.
        segmentation: When ``True``, evaluate both bbox and segm IoU. Defaults to ``False``.
        eval_interval: Run validation metrics every N epochs. Test metrics are
            always computed when ``trainer.test()`` is called.
        log_per_class_metrics: When ``False``, skip per-class AP computation
            (``MeanAveragePrecision(class_metrics=False)``) as well as the per-class logging/table.
        eval_base_model: When ``False`` (default), ``validation_step`` already forwarded through
            the EMA model directly (see ``TrainConfig.eval_base_model``), so the independent
            duplicate EMA forward pass this callback would otherwise run every validation batch
            is skipped and its predictions are routed to the EMA track. When ``True``,
            ``validation_step`` forwards the base model and this callback runs the second, EMA
            forward pass, so both models are evaluated from independent predictions.
        eval_backend: COCO evaluation backend, mirroring :attr:`~rfdetr.config.TrainConfig.eval_backend`.
            ``"vernier"`` is the default and computes fastest, ``"faster_coco_eval"`` is the previous
            evaluator, ``"ufcoco"`` selects ultrafast-pycocotools and ``"hotcoco_streaming"`` matches each batch as
            it arrives; all of them ship with ``rfdetr[train]`` and return identical metrics.
            The arguments after ``in_notebook`` moved up one position in v1.13, when ``eval_ema_only`` was removed, so
            a positional call written for v1.12 binds them to different parameters; pass them by keyword.
        min_class_support: Minimum ground-truth instances a class needs before it counts toward the gated headline
            ``<split>/mAP_50_95_gated`` (``segm_mAP_50_95_gated`` too for segmentation, and the ``ema_`` variants)
            and toward the macro-F1 the threshold sweep maximises. Classes below the floor still appear in the
            per-class table and in ``<split>/AP/<name>``. ``0`` disables gating. Forces per-class AP on in the
            metric even when ``log_per_class_metrics`` is ``False``.
        class_agnostic: Also evaluate with every label collapsed to one class, logged as
            ``<split>/mAP_50_95_agnostic`` and ``<split>/mAP_50_agnostic`` for val and test. Boxes only, and only
            for the model ``validation_step`` forwarded (the same track the macro-F1 sweep follows).
    """

    def __init__(
        self,
        max_dets: int = DEFAULT_KEYPOINT_MAX_DETS,
        segmentation: bool = False,
        eval_interval: int = 1,
        log_per_class_metrics: bool = True,
        keypoint_oks_sigmas: list[float] | None = None,
        in_notebook: bool | None = None,
        eval_base_model: bool = False,
        eval_backend: CocoEvalBackend = "vernier",
        min_class_support: int = 0,
        class_agnostic: bool = False,
    ) -> None:
        super().__init__()
        self._max_dets = max_dets
        self._segmentation = segmentation
        self._eval_interval = max(1, int(eval_interval))
        self._log_per_class_metrics = bool(log_per_class_metrics)
        self._eval_backend = eval_backend
        self._min_class_support = max(0, int(min_class_support))
        self._class_agnostic = bool(class_agnostic)
        # Built in setup(), alongside map_metric and for the same DDP reason.
        self.map_metric_agnostic: Any = None
        self._num_classes: int | None = None
        self._eval_base_model = bool(eval_base_model)
        self._class_names: list[str] = []
        self._cat_id_to_name: dict[int, str] = {}
        self._f1_local: dict[int, dict[str, Any]] = init_matching_accumulator()
        self._f1_train_local: dict[int, dict[str, Any]] = init_matching_accumulator()
        # Whether the EMA metric received ≥1 update this epoch.  Gates the EMA cross-rank
        # sync so it is issued symmetrically on all DDP ranks (see _should_compute_ema).
        self._ema_has_updates: bool = False
        self._missing_rich_warning_emitted: bool = False
        # Splits already warned about an empty ``min_class_support`` set; cleared when a fit starts.
        self._no_eligible_class_warned: set[str] = set()
        # Whether the support gate really applied, per logged ``*_gated`` key (False = all-class fallback).
        self._gated_applied_by_key: dict[str, bool] = {}
        self._output_widget: Any = None  # ipywidgets.Output, created lazily
        self._keypoint_mode: bool = False
        self._use_segm_metrics: bool = segmentation
        self._train_segm_skip_warned: bool = False
        self._keypoint_oks_metrics: dict[str, MetricKeypointOKS] = {}
        self._keypoint_oks_sigmas = keypoint_oks_sigmas
        # Each evaluation loader may have a distinct padded DistributedSampler. Keep its rule and local position
        # separate so Lightning's interleaved multi-loader hooks never apply loader 0's state to another split.
        self._eval_padding: dict[int, tuple[int, int, int]] = {}
        self._eval_samples_seen: dict[int, int] = {}
        # Crowd regions per evaluation split ("val"/"test"), resolved from the split's COCO annotations on first use.
        self._crowd_regions: dict[str, dict[int, list[CrowdRegion]]] = {}
        self._in_notebook: bool
        if in_notebook is None:
            self._in_notebook = _is_running_in_notebook()
        else:
            self._in_notebook = in_notebook

    # ------------------------------------------------------------------
    # PTL lifecycle hooks
    # ------------------------------------------------------------------

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Instantiate ``MeanAveragePrecision`` after DDP device placement.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            stage: One of ``"fit"``, ``"validate"``, ``"test"``, ``"predict"``.
        """
        model_config = getattr(pl_module, "model_config", None)
        # Some callback unit shims omit model_config; missing keypoint flag means bbox/segm evaluation.
        use_grouppose_keypoints = (
            getattr(model_config, "use_grouppose_keypoints", False) if model_config is not None else False
        )
        self._keypoint_mode = use_grouppose_keypoints is True
        self._use_segm_metrics = self._segmentation and not self._keypoint_mode
        iou_type: Any = ["bbox", "segm"] if self._use_segm_metrics else "bbox"
        kwargs: dict[str, Any] = dict(
            # Per-class AP is genuinely skipped (compute + state memory) when per-class logging is
            # off — with class_metrics=True the metric would still pay the per-class cost and the
            # flag would only gate result consumption (#416).
            # A support floor needs per-class AP to average over, whatever the logging flag says.
            class_metrics=self._per_class_ap_enabled,
            max_detection_thresholds=[1, 10, self._max_dets],
            # Disable torchmetrics' built-in cross-rank sync: its `gather_all_tensors` requires every
            # state tensor to have the same ndim on all ranks, but DDP seg validation produces
            # per-rank states that are scalar on some ranks and vectors on others, so the internal
            # sync issues a different number of collectives per rank and deadlocks (known torchmetrics
            # bug, #931/#449). The adapter merges state with the repo's fixed-order
            # `all_gather`, then compute() runs locally on the full set.
            sync_on_compute=False,
        )
        kwargs["backend"] = self._eval_backend
        # Only `hotcoco_streaming` reads it; unit shims may give a model_config without an integer class count.
        num_classes = getattr(model_config, "num_classes", None)
        # `Integral` admits `np.int64`, which a plain `int` check would turn into a logged streaming fallback. `bool`
        # is excluded because it is not a class count.
        self._num_classes = (
            int(num_classes)
            if isinstance(num_classes, numbers.Integral) and not isinstance(num_classes, bool)
            else None
        )
        kwargs["num_classes"] = self._num_classes
        self.map_metric = OnePassCocoMeanAveragePrecision(iou_type=iou_type, **kwargs)
        # The train split evaluates in one batch: streaming it would put matching inside every training step, which
        # `hotcoco_streaming` exists to keep out of the hot loop. `hotcoco` reports identical metrics.
        train_backend = "hotcoco" if self._eval_backend == "hotcoco_streaming" else self._eval_backend
        self.map_metric_train = OnePassCocoMeanAveragePrecision(
            iou_type=iou_type, **{**kwargs, "backend": train_backend}
        )
        # Separate metric for the EMA model.  Created deterministically on EVERY rank in
        # on_validation_epoch_start / on_test_epoch_start (see _prepare_ema_metric) so its
        # cross-rank compute() sync is issued symmetrically and cannot deadlock DDP val.
        self.map_metric_ema: Any = None
        # Class-agnostic metric: boxes only even under segmentation, and never streamed (one class, one batch).
        self.map_metric_agnostic = (
            OnePassCocoMeanAveragePrecision(
                iou_type="bbox",
                class_metrics=False,
                max_detection_thresholds=[1, 10, self._max_dets],
                backend=train_backend,
                sync_on_compute=False,
            )
            if self._class_agnostic
            else None
        )
        # A new fit/validate/test run may bring a different datamodule; resolve crowd regions afresh.
        self._crowd_regions = {}

    @property
    def _per_class_ap_enabled(self) -> bool:
        """Whether the mAP metrics must compute per-class AP (for logging, or for the support-gated mean)."""
        return self._log_per_class_metrics or self._min_class_support > 0

    def teardown(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Release the notebook output widget when the trainer exits.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            stage: One of ``"fit"``, ``"validate"``, ``"test"``, ``"predict"``.
        """
        self._output_widget = None

    def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve per-class names from the DataModule at the start of training.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        self._no_eligible_class_warned.clear()
        self._resolve_class_names(trainer)

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve per-class names for a standalone ``trainer.validate()`` run.

        ``on_fit_start`` does not fire on validate-only runs, so per-class AP would otherwise be labelled by numeric id.
        Skipped when names are already resolved (e.g. validation inside ``fit``).

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        if not self._cat_id_to_name:
            self._resolve_class_names(trainer)

    def on_test_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve per-class names for a standalone ``trainer.test()`` run.

        ``on_fit_start`` does not fire on test-only runs (e.g. :meth:`rfdetr.detr.RFDETR.evaluate`), so per-class AP
        would otherwise be labelled by numeric id. Skipped when names are already resolved.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        if not self._cat_id_to_name:
            self._resolve_class_names(trainer)

    def _resolve_class_names(self, trainer: Any) -> None:
        """Build the ``category_id → name`` mapping from the DataModule's COCO metadata.

        Resolves names from the first available dataset split (train, val, or test) so per-class AP is logged under the
        class name regardless of whether the dataset uses sequential or non-sequential category IDs, and regardless of
        which loop (fit / validate / test) is running.

        Args:
            trainer: The PTL Trainer.
        """
        dm = trainer.datamodule
        if dm is None:
            return
        if hasattr(dm, "class_names"):
            self._class_names = dm.class_names or []
        # Build cat_id → name from the COCO annotation object when available.
        for attr in ("_dataset_train", "_dataset_val", "_dataset_test"):
            dataset = getattr(dm, attr, None)
            if dataset is None:
                continue
            coco = getattr(dataset, "coco", None)
            if coco is not None and hasattr(coco, "cats"):
                if hasattr(coco, "label2cat"):
                    # remap_category_ids=True: dataset labels are 0-based contiguous
                    # indices.  label2cat maps remapped_label → original_cat_id;
                    # use it to build label → name so class IDs match predictions.
                    self._cat_id_to_name = {
                        label: coco.cats[cat_id]["name"] for label, cat_id in coco.label2cat.items()
                    }
                else:
                    # Raw COCO category IDs used as labels (standard COCO dataset).
                    self._cat_id_to_name = {k: v["name"] for k, v in coco.cats.items()}
                return
        # Fallback: treat class_names as 0-based sequential labels.
        self._cat_id_to_name = {i: name for i, name in enumerate(self._class_names)}

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Prepare the EMA metric on every rank before validation (keeps DDP collectives symmetric).

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        self.map_metric.reset()
        self._reset_agnostic_metric()
        self._f1_local = init_matching_accumulator()
        self._reset_keypoint_split("val")
        self._reset_keypoint_split("val_ema")
        self._reset_padding_filter(getattr(trainer, "val_dataloaders", None))
        self._prepare_ema_metric(trainer)

    def on_test_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset ``_ema_has_updates`` before test to prevent stale validation state from triggering EMA compute.

        ``on_test_batch_end`` never sets ``_ema_has_updates = True``, so EMA compute is always skipped during
        test (test metrics already reflect the EMA model via checkpoint loading in
        :class:`~rfdetr.training.callbacks.best_model.BestModelCallback`).  Without this hook a stale ``True`` value
        left by a preceding validation epoch would make ``_should_compute_ema`` return ``True``, causing an
        empty-state EMA compute pass that logs sentinel ``-1`` values.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        self.map_metric.reset()
        self._reset_agnostic_metric()
        self._f1_local = init_matching_accumulator()
        self._reset_keypoint_split("test")
        self._reset_padding_filter(getattr(trainer, "test_dataloaders", None))
        self._prepare_ema_metric(trainer)

    def on_train_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Accumulate train predictions for optional train-split mAP logging.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            outputs: Return value of ``training_step``.
            batch: The device-transferred batch (unused here).
            batch_idx: Batch index within the training epoch.
        """
        if getattr(getattr(pl_module, "train_config", None), "compute_train_metrics", False) is not True:
            return
        if self._eval_interval > 1 and not self._is_metric_epoch(trainer):
            return
        if not isinstance(outputs, dict) or "results" not in outputs or "targets" not in outputs:
            return

        self._sync_xla_metric_inputs(pl_module)
        preds: list[dict[str, Tensor]] = self._convert_preds(outputs["results"])
        # preds omitted: training pred_masks is a sparse dict lacking "masks", so passing it here is inert.
        targets = self._convert_targets(outputs["targets"])
        # In training mode pred_masks is a sparse dict, excluded from postprocess inputs, so
        # preds have no masks key.  torchmetrics requires it when iou_type includes "segm" → skip.
        if self._use_segm_metrics and preds and "masks" not in preds[0]:
            if not self._train_segm_skip_warned:
                logger.info(
                    "Train-split segmentation mAP skipped: pred_masks is a sparse dict during training "
                    "(sparse_forward).  Only val/test segm mAP is available."
                )
                self._train_segm_skip_warned = True
            return
        self.map_metric_train.update(preds, targets)

        iou_type = "segm" if self._use_segm_metrics else "bbox"
        batch_matching = build_matching_data(preds, targets, iou_threshold=0.5, iou_type=iou_type)
        merge_matching_data(self._f1_train_local, batch_matching)
        self._update_keypoint_oks_metric(trainer, outputs, split="train")

    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Compute optional train-split mAP at the end of the training epoch.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        if getattr(getattr(pl_module, "train_config", None), "compute_train_metrics", False) is not True:
            self.map_metric_train.reset()
            self._f1_train_local = init_matching_accumulator()
            self._reset_keypoint_split("train")
            return
        if self._eval_interval > 1 and not self._is_metric_epoch(trainer):
            self.map_metric_train.reset()
            self._f1_train_local = init_matching_accumulator()
            self._reset_keypoint_split("train")
            return
        self._compute_and_log(trainer, pl_module, "train", metric=self.map_metric_train)

    def _is_metric_epoch(self, trainer: Any) -> bool:
        """Decide whether the current epoch falls on an ``_eval_interval`` boundary (or is the final epoch).

        Shared by :meth:`on_train_batch_end` (skip accumulation on non-eval epochs) and
        :meth:`on_train_epoch_end` (skip compute/log and reset accumulators instead).

        Args:
            trainer: The PTL Trainer.

        Returns:
            ``True`` when this epoch should accumulate and log train metrics.
        """
        current_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        max_epochs = getattr(trainer, "max_epochs", None)
        is_last_epoch = isinstance(max_epochs, int) and max_epochs > 0 and current_epoch >= max_epochs
        return current_epoch % self._eval_interval == 0 or is_last_epoch

    def on_validation_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate predictions and matching data for one validation batch.

        Expects ``outputs`` to be the dict returned by ``RFDETRModelModule.validation_step``: ``{"results": list[dict],
        "targets": list[dict]}``.

        When an EMA callback is present the EMA model is run on the same batch in a separate ``torch.no_grad()`` forward
        pass so that base and EMA metrics are computed from independent predictions.

        Unless ``eval_base_model`` is set, and once the EMA model has warmed up, ``validation_step`` already
        forwarded through the EMA-averaged weights (see ``RFDETRModelModule._resolve_eval_model``) — these
        predictions are routed to the EMA mAP/checkpoint track (``map_metric_ema`` / ``val/ema_*``) instead of
        the regular one, which never ran a base-model forward pass this batch. Without this routing, the regular
        ``val/mAP_50_95`` key would silently reflect EMA quality while ``BestModelCallback`` checkpoints the
        (unevaluated) base weights under that key — a metric/weights mismatch. ``_compute_and_log`` then mirrors
        the EMA score onto the primary key so monitors keep receiving a real number, and ``BestModelCallback``
        suppresses its base-weights track for the same reason (see its ``evaluates_base_model`` argument).

        The macro-F1 sweep (``val/F1``) has no parallel EMA-tracked accumulator and always follows
        ``validation_step``'s own forward — which under the default is the same EMA model the mirrored
        ``val/mAP_50_95`` reports, so the two agree. Under ``eval_base_model=True`` both follow the base model
        instead, and the EMA track has no F1 counterpart.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            outputs: Return value of ``validation_step``.
            batch: The device-transferred batch ``(samples, targets)``.
            batch_idx: Batch index within the validation epoch.
            dataloader_idx: Index selecting the validation loader's padding rule.
        """
        if not isinstance(outputs, Mapping):
            return
        batch_targets = outputs["targets"]
        keep = self._next_real_sample_mask(len(batch_targets), dataloader_idx)
        if not all(keep):
            # A batch that is padding through and through (a split smaller than world_size) still flows on as
            # empty lists: the accumulators record the update, so this rank votes like every other in the
            # epoch-end collectives instead of sitting them out and stalling or vetoing the ranks that have data.
            outputs = {
                "results": [item for item, real in zip(outputs["results"], keep) if real],
                "targets": [item for item, real in zip(batch_targets, keep) if real],
            }
        self._sync_xla_metric_inputs(pl_module)
        preds: list[dict[str, Tensor]] = self._convert_preds(outputs["results"])
        crowd_regions = self._get_crowd_regions(trainer, "val")
        targets = self._convert_targets(
            outputs["targets"], preds if self._use_segm_metrics else None, crowd_regions=crowd_regions
        )
        # ema_cb._average_model availability is rank-invariant (EMA updates fire on the same
        # global step on every rank), so per-rank EMA-forward decisions stay consistent.
        ema_cb = self._get_ema_callback(trainer)
        ema_inner = _get_ema_inner_module(ema_cb)
        used_ema_forward = not self._eval_base_model and ema_inner is not None
        if used_ema_forward:
            if self.map_metric_ema is not None:
                self.map_metric_ema.update(preds, targets)
                self._ema_has_updates = True
        else:
            self.map_metric.update(preds, targets)
        # Follows validation_step's own forward (base or EMA), like the macro-F1 sweep below.
        self._update_agnostic_metric(preds, targets)

        iou_type = "segm" if self._use_segm_metrics else "bbox"
        batch_matching = build_matching_data(preds, targets, iou_threshold=0.5, iou_type=iou_type)
        merge_matching_data(self._f1_local, batch_matching)
        self._update_keypoint_oks_metric(trainer, outputs, split="val_ema" if used_ema_forward else "val")

        # Run EMA model separately on the same batch so that base and EMA metrics
        # are computed from independent forward passes rather than being aliases.
        # The EMA metric object itself is created on every rank in
        # on_validation_epoch_start (_prepare_ema_metric); here we only run the EMA
        # forward pass + update when the averaged model is available.
        # Skipped entirely unless eval_base_model=True: validation_step already forwarded through
        # the EMA model directly (RFDETRModelModule._resolve_eval_model) and the primary preds
        # above are already routed to the EMA track, so this second, independent EMA forward
        # pass would be pure duplicate compute (#416) — the ~3-3.5%-of-epoch saving PR12 claims.
        if self._eval_base_model and ema_cb is not None and ema_inner is not None and self.map_metric_ema is not None:
            samples, _ = batch
            # The forward runs on the whole batch (padding included) so the orig_size row count matches; the
            # postprocessed results are then trimmed with the same mask as the primary track.
            orig_sizes = torch.stack([t["orig_size"] for t in batch_targets]).to(pl_module.device)
            ema_underlying = ema_inner.model
            with torch.no_grad():
                ema_underlying.eval()  # AveragedModel deepcopy is not managed by PTL
                ema_outputs = ema_underlying(samples)
                ema_results = pl_module.postprocess(ema_outputs, orig_sizes)
            if not all(keep):
                ema_results = [item for item, real in zip(ema_results, keep) if real]
            self._sync_xla_metric_inputs(pl_module)
            ema_preds = self._convert_preds(ema_results)
            # Outside segmentation the conversion has no prediction-dependent input, so redoing it here would
            # recompute the same boxes and repeat the same orig_size host transfer for every validation batch.
            # Reuse is safe because both accumulators store detached CPU copies of what they are handed
            # (OnePassCocoMeanAveragePrecision.update) rather than holding on to the caller's dicts, and the
            # macro-F1 accumulator between the two updates only reads them.
            ema_targets = (
                self._convert_targets(outputs["targets"], ema_preds, crowd_regions=crowd_regions)
                if self._use_segm_metrics
                else targets
            )
            self.map_metric_ema.update(ema_preds, ema_targets)
            self._update_keypoint_oks_metric(
                trainer,
                {"results": ema_results, "targets": outputs["targets"]},
                split="val_ema",
            )
            self._ema_has_updates = True

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Compute and log mAP and F1 metrics at the end of the validation epoch.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        if self._eval_interval > 1:
            current_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
            max_epochs = getattr(trainer, "max_epochs", None)
            is_last_epoch = isinstance(max_epochs, int) and max_epochs > 0 and current_epoch >= max_epochs
            if current_epoch % self._eval_interval != 0 and not is_last_epoch:
                self.map_metric.reset()
                if self.map_metric_ema is not None:
                    self.map_metric_ema.reset()
                self._reset_agnostic_metric()
                self._f1_local = init_matching_accumulator()
                self._reset_keypoint_split("val")
                self._reset_keypoint_split("val_ema")
                return
        self._compute_and_log(trainer, pl_module, "val")

    def on_test_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate predictions and matching data for one test batch.

        Mirrors :meth:`on_validation_batch_end` for the test evaluation loop triggered by ``trainer.test()`` at the end
        of training.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            outputs: Return value of ``test_step``.
            batch: Raw batch (unused here).
            batch_idx: Batch index within the test epoch.
            dataloader_idx: Index selecting the test loader's padding rule.
        """
        if not isinstance(outputs, Mapping):
            return
        keep = self._next_real_sample_mask(len(outputs["targets"]), dataloader_idx)
        if not all(keep):
            # Same as the validation hook: an all-padding batch flows on as empty lists so every rank stays a
            # participant in the epoch-end collectives.
            outputs = {
                "results": [item for item, real in zip(outputs["results"], keep) if real],
                "targets": [item for item, real in zip(outputs["targets"], keep) if real],
            }
        self._sync_xla_metric_inputs(pl_module)
        preds: list[dict[str, Tensor]] = self._convert_preds(outputs["results"])
        targets = self._convert_targets(
            outputs["targets"],
            preds if self._use_segm_metrics else None,
            crowd_regions=self._get_crowd_regions(trainer, "test"),
        )

        self.map_metric.update(preds, targets)
        self._update_agnostic_metric(preds, targets)

        iou_type = "segm" if self._use_segm_metrics else "bbox"
        batch_matching = build_matching_data(preds, targets, iou_threshold=0.5, iou_type=iou_type)
        merge_matching_data(self._f1_local, batch_matching)
        self._update_keypoint_oks_metric(trainer, outputs, split="test")

    def on_test_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Compute and log mAP and F1 under ``test/`` prefix at end of test epoch.

        Mirrors :meth:`on_validation_epoch_end` for the test evaluation loop.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
        """
        self._compute_and_log(trainer, pl_module, "test")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reset_padding_filter(self, dataloaders: Any) -> None:
        """Derive this epoch's DistributedSampler padding rule from the evaluation loader and reset the counter.

        Lightning replaces the evaluation loader's ``SequentialSampler`` with a ``DistributedSampler`` that pads the
        index list to a multiple of ``world_size`` by repeating the leading indices, so up to ``world_size - 1``
        images are forwarded twice per epoch. Rank ``r`` receives global positions ``r, r + W, r + 2W, ...`` in order
        (``shuffle=False``), and a position at or past the dataset length is such a repeat. The forward still runs
        on those samples (keeping every rank's batch count equal, which the epoch-end collectives rely on); only the
        metric accumulators skip them, so each image is scored exactly once across ranks.

        Args:
            dataloaders: ``trainer.val_dataloaders`` or ``trainer.test_dataloaders`` (a loader or a list of them).
        """
        self._eval_samples_seen = {}
        self._eval_padding = {}
        loaders = dataloaders if isinstance(dataloaders, (list, tuple)) else [dataloaders]
        for dataloader_idx, loader in enumerate(loaders):
            sampler = getattr(loader, "sampler", None)
            if not isinstance(sampler, DistributedSampler) or sampler.shuffle or sampler.drop_last:
                continue
            dataset_len = len(sampler.dataset)  # type: ignore[arg-type]
            if sampler.total_size > dataset_len:
                self._eval_padding[dataloader_idx] = (sampler.rank, sampler.num_replicas, dataset_len)

    def _next_real_sample_mask(self, count: int, dataloader_idx: int) -> list[bool]:
        """Return, for the next ``count`` samples on this rank, whether each is a real image rather than padding.

        Args:
            count: Number of samples in the batch being accumulated.
            dataloader_idx: Index selecting the evaluation loader's independent sample position and sampler rule.

        Returns:
            One flag per sample, in batch order; all ``True`` when the split is not padded.
        """
        first = self._eval_samples_seen.get(dataloader_idx, 0)
        self._eval_samples_seen[dataloader_idx] = first + count
        padding = self._eval_padding.get(dataloader_idx)
        if padding is None:
            return [True] * count
        rank, num_replicas, dataset_len = padding
        return [rank + (first + offset) * num_replicas < dataset_len for offset in range(count)]

    @staticmethod
    def _sync_xla_metric_inputs(pl_module: Any) -> None:
        """Materialize all live XLA outputs before metric code starts reading individual tensors on the host.

        COCO accumulation keeps CPU-owned state, and target conversion, mAP, F1, and keypoint paths each read
        different leaves from the same lazy evaluation graph. Without one shared boundary, the first ``.tolist()``
        or ``.cpu()`` compiles only the requested leaf; later reads then compile overlapping graph fragments. A
        single XLA step boundary makes those reads transfers from one materialized result instead.

        Args:
            pl_module: Lightning module supplying the active device.
        """
        if getattr(getattr(pl_module, "device", None), "type", None) != "xla":
            return
        import torch_xla  # type: ignore[import-not-found]

        torch_xla.sync(wait=True)

    def _compute_and_log_ema_metrics(
        self, trainer: Any, pl_module: Any, split: str, pfx: str, mar_key: str, eligible_cids: set[int] | None = None
    ) -> tuple[bool, dict[str, Any] | None]:
        """Compute, log, and reset ``map_metric_ema`` if every rank agrees it has data this epoch.

        Extracted out of :meth:`_compute_and_log` so its early-return branch (base ``metric`` empty)
        can call it too — when the base model is not evaluated it never accumulates updates (see
        ``on_validation_batch_end``), so gating EMA logging on the base metric's own guard silently
        drops the EMA metrics as well, leaving the epoch with no validation output at all (#1285).

        The EMA ``compute()`` triggers a cross-rank metric sync, so it must be issued by EVERY rank
        or none: a rank whose EMA metric is empty/absent would otherwise skip this collective and
        desync the DDP collective sequence, deadlocking validation (#931 / #449).
        ``_should_compute_ema`` makes the decision unanimous across ranks.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            split: Metric namespace — ``"val"`` or ``"test"``.
            pfx: torchmetrics key prefix (``"bbox_"`` when ``iou_type`` is a list, else ``""``).
            mar_key: Prefixed AR metric key for ``self._max_dets``.
            eligible_cids: Category ids meeting ``min_class_support``; the gated EMA keys are logged when given.

        Returns:
            ``(should_compute_ema, ema_metrics)`` — whether the EMA metrics were actually computed
            and logged this call (callers use this to decide whether the parallel EMA keypoint split
            should also be logged or reset), and the raw ``compute()`` output when they were, else
            ``None``. Callers that also need per-class EMA data (see ``_print_ema_only_summary``)
            reuse this instead of calling ``compute()`` a second time.
        """
        should_compute_ema = self._should_compute_ema(pl_module)
        ema_metrics: dict[str, Any] | None = None
        if should_compute_ema:
            self.map_metric_ema.merge_distributed_state()
            ema_metrics = self._compute_map_metric(trainer, self.map_metric_ema)
            pl_module.log(
                f"{split}/ema_mAP_50_95",
                ema_metrics[f"{pfx}map"],
                prog_bar=True,
                logger=True,
                on_step=False,
                on_epoch=True,
            )
            pl_module.log(f"{split}/ema_mAP_50", ema_metrics[f"{pfx}map_50"], logger=True, on_step=False, on_epoch=True)
            pl_module.log(f"{split}/ema_mAP_75", ema_metrics[f"{pfx}map_75"], logger=True, on_step=False, on_epoch=True)
            pl_module.log(f"{split}/ema_mAR", ema_metrics[mar_key], logger=True, on_step=False, on_epoch=True)
            trainer.callback_metrics[f"{split}/ema_mAP_50_95"] = ema_metrics[f"{pfx}map"].detach().cpu()
            trainer.callback_metrics[f"{split}/ema_mAP_50"] = ema_metrics[f"{pfx}map_50"].detach().cpu()
            trainer.callback_metrics[f"{split}/ema_mAP_75"] = ema_metrics[f"{pfx}map_75"].detach().cpu()
            trainer.callback_metrics[f"{split}/ema_mAR"] = ema_metrics[mar_key].detach().cpu()
            if self._use_segm_metrics:
                pl_module.log(
                    f"{split}/ema_segm_mAP_50_95", ema_metrics["segm_map"], logger=True, on_step=False, on_epoch=True
                )
                pl_module.log(
                    f"{split}/ema_segm_mAP_50", ema_metrics["segm_map_50"], logger=True, on_step=False, on_epoch=True
                )
                trainer.callback_metrics[f"{split}/ema_segm_mAP_50_95"] = ema_metrics["segm_map"].detach().cpu()
                trainer.callback_metrics[f"{split}/ema_segm_mAP_50"] = ema_metrics["segm_map_50"].detach().cpu()
            if eligible_cids is not None:
                self._log_gated_map(trainer, pl_module, split, ema_metrics, pfx, eligible_cids, metric_prefix="ema_")
            self.map_metric_ema.reset()
            self._ema_has_updates = False
        elif self.map_metric_ema is not None:
            # Not all ranks have EMA data this epoch (e.g. EMA not yet warmed up) → skip the
            # sync uniformly on every rank, but clear local state so the next epoch is clean.
            self.map_metric_ema.reset()
            self._ema_has_updates = False
        return should_compute_ema, ema_metrics

    def _mirror_ema_metrics_to_primary_keys(self, trainer: Any, pl_module: Any, split: str) -> None:
        """Copy every ``{split}/ema_<name>`` scalar onto ``{split}/<name>`` when the EMA track is the only one.

        Called only from the branch where the base ``metric`` accumulated nothing, so the primary keys are
        genuinely unwritten this epoch and nothing can be overwritten. Without the mirror, the epoch's real
        score reaches ``val/ema_mAP_50_95`` alone and every scheduler, early-stopping hook, checkpoint monitor
        and dashboard watching ``val/mAP_50_95`` silently sees nothing, which the default evaluation policy
        (``TrainConfig.eval_base_model=False``) cannot afford.

        Mirroring the whole ``ema_`` prefix rather than an enumerated key list keeps the primary namespace in
        step with whatever the EMA track logged for the task at hand — box, segmentation and keypoint keys
        alike, including the task-specific key ``BestModelCallback``/``RFDETREarlyStopping`` monitor. Per-class AP is
        mirrored separately in the EMA-only summary because it is logged outside ``trainer.callback_metrics``.

        The mirrored score comes from the EMA weights, so ``BestModelCallback`` must not run its base-weights
        track against it — see its ``evaluates_base_model`` argument, which trainer.py wires from the same
        config field.

        Args:
            trainer: The PTL Trainer, whose ``callback_metrics`` supplies and receives the mirrored values.
            pl_module: The LightningModule used to log the mirrored scalars to external loggers.
            split: Metric namespace — ``"val"`` (the only split that reaches this method).
        """
        ema_prefix = f"{split}/ema_"
        for key in [k for k in trainer.callback_metrics if k.startswith(ema_prefix)]:
            metric_name = key[len(ema_prefix) :]
            primary_key = f"{split}/{metric_name}"
            value = trainer.callback_metrics[key]
            trainer.callback_metrics[primary_key] = value
            # Headline AP keeps its progress-bar slot: `_compute_and_log` shows `{split}/mAP_50_95` there on a
            # base-model epoch, so a default (EMA-only) epoch would otherwise silently lose it from the bar.
            prog_bar = metric_name.lower().endswith("map_50_95")
            pl_module.log(primary_key, value, prog_bar=prog_bar, logger=True, on_step=False, on_epoch=True)

    def _compute_and_log_f1_metrics(
        self,
        trainer: Any,
        pl_module: Any,
        split: str,
        f1_local: dict[int, dict[str, Any]],
        merged: dict[int, dict[str, Any]] | None = None,
    ) -> tuple[dict[str, float], dict[int, dict[str, float]]]:
        """Sweep confidence thresholds over ``f1_local``, log ``{split}/F1`` (+precision/recall), return per-class F1.

        Independent of ``self.map_metric``/``self.map_metric_ema``: ``f1_local`` accumulates every batch's matching
        data via ``merge_matching_data`` in ``on_validation_batch_end`` unconditionally, regardless of which mAP
        track (base vs EMA) that batch's predictions were routed to. Extracted so the empty-``metric`` early-return
        branch of :meth:`_compute_and_log` can also call it — when the base model is not evaluated ``f1_local`` is the
        only accumulator with real data this epoch, so discarding it via ``_reset_f1_local`` without computing would
        silently drop ``val/F1`` too, even though real matching data was collected (#1285).

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            split: Metric namespace — ``"val"``, ``"test"``, or ``"train"``.
            f1_local: Per-category matching accumulator for this split.
            merged: ``f1_local`` already merged across ranks by the caller (who needed the per-class ground-truth
                counts first); ``None`` merges it here.

        Returns:
            ``(overall, f1_by_cid)`` — ``overall`` has keys ``"F1"``, ``"Precision"``, ``"Recall"``; ``f1_by_cid``
            maps category_id to its per-class ``f1``/``precision``/``recall`` at the best macro-F1 threshold
            (empty when no matching data was accumulated).
        """
        if merged is None:
            merged = distributed_merge_matching_data(f1_local)
        f1_by_cid: dict[int, dict[str, float]] = {}
        if merged:
            sorted_ids = sorted(merged.keys())
            per_class_list = [merged[cid] for cid in sorted_ids]
            classes_with_gt = [i for i, cid in enumerate(sorted_ids) if merged[cid]["total_gt"] > 0]
            if self._min_class_support > 0:
                # Sweep for the classes with enough ground truth to measure; per-class rows still cover every class.
                gated_idx = [
                    i for i, cid in enumerate(sorted_ids) if merged[cid]["total_gt"] >= self._min_class_support
                ]
                classes_with_gt = gated_idx or classes_with_gt
            f1_results = sweep_confidence_thresholds(per_class_list, np.linspace(0, 1, 101), classes_with_gt)
            best = max(f1_results, key=lambda x: x["macro_f1"])
            overall = {
                "F1": float(best["macro_f1"]),
                "Precision": float(best["macro_precision"]),
                "Recall": float(best["macro_recall"]),
            }
            for k, cid in enumerate(sorted_ids):
                f1_by_cid[cid] = {
                    "f1": float(best["per_class_f1"][k]),
                    "precision": float(best["per_class_prec"][k]),
                    "recall": float(best["per_class_rec"][k]),
                }
        else:
            overall = {"F1": 0.0, "Precision": 0.0, "Recall": 0.0}
        pl_module.log(f"{split}/F1", overall["F1"], prog_bar=True, logger=True, on_step=False, on_epoch=True)
        pl_module.log(f"{split}/precision", overall["Precision"], logger=True, on_step=False, on_epoch=True)
        pl_module.log(f"{split}/recall", overall["Recall"], logger=True, on_step=False, on_epoch=True)
        trainer.callback_metrics[f"{split}/F1"] = torch.tensor(overall["F1"])
        trainer.callback_metrics[f"{split}/precision"] = torch.tensor(overall["Precision"])
        trainer.callback_metrics[f"{split}/recall"] = torch.tensor(overall["Recall"])
        return overall, f1_by_cid

    def _any_rank_has_updates(self, metric: Any, pl_module: Any) -> bool:
        """Vote — identically on every rank — whether *any* rank has updates for *metric*.

        ``metric.has_updates`` only reflects local per-rank state; branching on it directly lets ranks
        diverge on whether they enter ``merge_distributed_state()``'s ``all_gather`` collectives next,
        desynchronising the DDP collective sequence and deadlocking validation. This makes the decision
        collectively instead. Unlike ``_should_compute_ema``'s ``all_reduce(MIN)`` (unanimous — skip
        whenever any rank is empty, intentionally conservative to avoid discarding EMA state on an
        uneven epoch), this uses ``all_reduce(MAX)``: the base/train mAP path must not silently drop a
        populated rank's data just because a sibling rank's shard was empty, so any single rank voting 1
        makes every rank enter the merge (``merge_distributed_state()`` treats an empty local shard as a
        no-op contribution to the gather).

        Args:
            metric: The mAP accumulator to check (``self.map_metric`` or a split-specific variant).
            pl_module: The LightningModule (provides the device for the reduction).

        Returns:
            ``True`` iff at least one rank accumulated updates this epoch, making it safe — and
            necessary — for every rank to enter ``merge_distributed_state()`` identically.
        """
        vote = 1 if metric.has_updates else 0
        if is_dist_avail_and_initialized():
            flag = torch.tensor([vote], device=getattr(pl_module, "device", "cpu"))
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            vote = int(flag.item())
        return bool(vote)

    def _compute_and_log(self, trainer: Any, pl_module: Any, split: str, *, metric: Any | None = None) -> None:
        """Shared epoch-end logic for validation and test evaluation loops.

        Computes mAP (via ``self.map_metric``), runs the F1 confidence-threshold sweep, logs all scalar metrics via
        ``pl_module.log``, prints two summary tables to the terminal, and resets internal accumulators.  When
        ``self.map_metric_ema`` is set, EMA variants of all metrics (including ``ema_segm_mAP_50_95`` and
        ``ema_segm_mAP_50`` for segmentation models) are logged under the same ``split/`` namespace.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            split: Metric namespace — ``"val"`` or ``"test"``.
            metric: Optional split-specific mAP accumulator. Defaults to the validation/test accumulator.
        """
        metric = self.map_metric if metric is None else metric
        f1_local = self._f1_train_local if split == "train" else self._f1_local
        # torchmetrics prefixes all keys when iou_type is a list (e.g. "bbox_map"). Computed
        # up front (pure, independent of `metric`) so the early-return branch below can also
        # use it to log the EMA-only track when the base model is not evaluated (#1285).
        pfx = "bbox_" if self._use_segm_metrics else ""
        mar_key = f"{pfx}mar_{self._max_dets}"
        if not self._any_rank_has_updates(metric, pl_module):
            metric.reset()
            self._reset_keypoint_split(split)
            if split not in ("val", "train"):
                self._reset_agnostic_metric()
            # Unless `eval_base_model` is set, on_validation_batch_end routes every prediction to
            # map_metric_ema instead of `metric` (see its docstring), so `metric` never
            # accumulates any update this epoch — that must not also suppress the EMA metrics,
            # or such a run logs no validation output at all (#1285). train/test never
            # populate map_metric_ema this way (on_test_epoch_start resets _ema_has_updates for
            # test, and on_train_epoch_end never reaches this branch with stale EMA state from a
            # prior validation epoch under normal use), so this is scoped to "val" only.
            if split == "val":
                # Merged ahead of the EMA metrics: its per-class ground-truth counts decide the gated set.
                merged = distributed_merge_matching_data(f1_local)
                support_by_cid, eligible_cids = self._class_support(merged)
                self._warn_if_no_eligible_class(trainer, split, eligible_cids)
                should_compute_ema, ema_metrics = self._compute_and_log_ema_metrics(
                    trainer, pl_module, split, pfx, mar_key, eligible_cids
                )
                agnostic_overall = self._compute_and_log_agnostic_map(trainer, pl_module, split)
                if should_compute_ema:
                    self._compute_and_log_keypoint_map(
                        "val_ema", pl_module, trainer, log_split="val", metric_prefix="ema_"
                    )
                    self._mirror_ema_metrics_to_primary_keys(trainer, pl_module, split)
                else:
                    self._reset_keypoint_split("val_ema")
                # f1_local accumulates every batch's matching data unconditionally in
                # on_validation_batch_end (merge_matching_data runs outside the used_ema_forward
                # branch), independent of which mAP track a batch's predictions were routed to.
                # When the base model is not evaluated `metric` never updates but f1_local does — computing it here
                # instead of via the unconditional _reset_f1_local below prevents val/F1 from
                # silently going unlogged even though real matching data was collected (#1285).
                f1_overall, f1_by_cid = self._compute_and_log_f1_metrics(
                    trainer, pl_module, split, f1_local, merged=merged
                )
                # The normal per-class/table path below only ever reads from the base `metric`,
                # which never has data here — without this, an EMA-only epoch prints no console table
                # for the whole run even though ema_metrics has real per-class data (#1285).
                if should_compute_ema and ema_metrics is not None:
                    self._print_ema_only_summary(
                        trainer,
                        pl_module,
                        split,
                        pfx,
                        mar_key,
                        ema_metrics,
                        {**f1_overall, **agnostic_overall},
                        f1_by_cid,
                        support_by_cid=support_by_cid,
                    )
            self._reset_f1_local(split)
            logger.debug("Skipping %s COCO metric compute because no predictions were accumulated.", split)
            return

        # Merge per-rank state across ranks ourselves (DDP-safe, fixed-shape gather) before the
        # metric computes locally — replaces torchmetrics' deadlock-prone internal sync. No-op when
        # not distributed. Every rank reaches this call once the vote above agrees at least one rank
        # has updates, so the collectives stay symmetric even on a rank whose own shard was empty.
        metric.merge_distributed_state()
        metrics = self._compute_map_metric(trainer, metric)
        # Merged ahead of the metrics that consume it: per-class ground-truth counts decide the gated set. A
        # collective, so it stays unconditional and in the same position on every rank.
        merged = distributed_merge_matching_data(f1_local)
        support_by_cid, eligible_cids = self._class_support(merged)
        self._warn_if_no_eligible_class(trainer, split, eligible_cids)

        overall: dict[str, float] = {
            "mAP 50:95": float(metrics[f"{pfx}map"]),
            "mAP 50": float(metrics[f"{pfx}map_50"]),
            "mAP 75": float(metrics[f"{pfx}map_75"]),
            f"mAR @{self._max_dets}": float(metrics[mar_key]),
        }

        pl_module.log(
            f"{split}/mAP_50_95", metrics[f"{pfx}map"], prog_bar=True, logger=True, on_step=False, on_epoch=True
        )
        pl_module.log(
            f"{split}/mAP_50", metrics[f"{pfx}map_50"], prog_bar=True, logger=True, on_step=False, on_epoch=True
        )
        pl_module.log(f"{split}/mAP_75", metrics[f"{pfx}map_75"], logger=True, on_step=False, on_epoch=True)
        pl_module.log(f"{split}/mAR", metrics[mar_key], logger=True, on_step=False, on_epoch=True)

        # Write directly into callback_metrics so ModelCheckpoint / EarlyStopping
        # read fresh values each epoch.  pl_module.log() from a callback's
        # on_*_epoch_end goes only to logged_metrics (external loggers), not to
        # callback_metrics, so checkpointing would see stale values otherwise.
        trainer.callback_metrics[f"{split}/mAP_50_95"] = metrics[f"{pfx}map"].detach().cpu()
        trainer.callback_metrics[f"{split}/mAP_50"] = metrics[f"{pfx}map_50"].detach().cpu()
        trainer.callback_metrics[f"{split}/mAP_75"] = metrics[f"{pfx}map_75"].detach().cpu()
        trainer.callback_metrics[f"{split}/mAR"] = metrics[mar_key].detach().cpu()

        if eligible_cids is not None:
            overall.update(self._log_gated_map(trainer, pl_module, split, metrics, pfx, eligible_cids))
        if split != "train":
            overall.update(self._compute_and_log_agnostic_map(trainer, pl_module, split))

        should_compute_ema, _ema_metrics = self._compute_and_log_ema_metrics(
            trainer, pl_module, split, pfx, mar_key, eligible_cids
        )

        if self._use_segm_metrics:
            overall["segm mAP 50:95"] = float(metrics["segm_map"])
            overall["segm mAP 50"] = float(metrics["segm_map_50"])
            pl_module.log(f"{split}/segm_mAP_50_95", metrics["segm_map"], logger=True, on_step=False, on_epoch=True)
            pl_module.log(f"{split}/segm_mAP_50", metrics["segm_map_50"], logger=True, on_step=False, on_epoch=True)
            trainer.callback_metrics[f"{split}/segm_mAP_50_95"] = metrics["segm_map"].detach().cpu()
            trainer.callback_metrics[f"{split}/segm_mAP_50"] = metrics["segm_map_50"].detach().cpu()

        # F1 sweep — run first so per-class F1/prec/rec are available when
        # building the unified per-class table rows below.
        f1_overall, f1_by_cid = self._compute_and_log_f1_metrics(trainer, pl_module, split, f1_local, merged=merged)
        overall.update(f1_overall)

        # Defensive normalization, not currently triggered: OnePassCocoMeanAveragePrecision.compute()
        # (coco_map.py) always returns `classes` and `*_per_class` as 1-d tensors, even for a single
        # class (`torch.tensor([id])` / `torch.full((1,), ...)`), so this branch is dead against the
        # installed torchmetrics 1.8.2 adapter today. Kept as a guard in case that invariant ever
        # changes; ensure it is always 1-d before iterating.
        if "classes" in metrics and metrics["classes"].ndim == 0:
            metrics = dict(metrics)
            metrics["classes"] = metrics["classes"].unsqueeze(0)
            for metric_key in list(metrics):
                value = metrics[metric_key]
                if isinstance(value, Tensor) and value.ndim == 0 and "per_class" in metric_key:
                    metrics[metric_key] = value.unsqueeze(0)

        # Per-class AR from torchmetrics (keyed by category_id).  Gated on
        # self._log_per_class_metrics like the AP path (_build_per_class_rows) —
        # with the flag off, torchmetrics still emits a 0-d mar_*_per_class
        # (class_metrics=False collapses per-class state), which the ndim==0
        # normalizer above only unsqueezes for a genuinely single-class batch,
        # so zip() against a 1-d `classes` would raise TypeError: iteration
        # over a 0-d tensor.  Skipping also avoids computing ar_by_cid when
        # _build_per_class_rows would discard it anyway.
        ar_pc_key = f"{pfx}mar_{self._max_dets}_per_class"
        ar_by_cid: dict[int, float] = {}
        if self._log_per_class_metrics and ar_pc_key in metrics and "classes" in metrics:
            for class_id, ar in zip(metrics["classes"], metrics[ar_pc_key]):
                ar_by_cid[int(class_id)] = float(ar)

        # Unified per-class rows: AP 50:95 | AR | F1 | Precision | Recall
        # Classes with no ground-truth annotations are skipped (pycocotools
        # returns -1 for AP and torchmetrics returns NaN for AR on such classes,
        # so they would show as all dashes in the table).
        per_class = self._build_per_class_rows(
            metrics=metrics,
            pfx=pfx,
            split=split,
            pl_module=pl_module,
            ar_by_cid=ar_by_cid,
            f1_by_cid=f1_by_cid,
            support_by_cid=support_by_cid,
        )

        self._print_metrics_tables(trainer, split, overall, per_class)
        self._compute_and_log_keypoint_map(split, pl_module, trainer)
        if split == "val" and should_compute_ema:
            self._compute_and_log_keypoint_map("val_ema", pl_module, trainer, log_split="val", metric_prefix="ema_")
        elif split == "val":
            self._reset_keypoint_split("val_ema")
        metric.reset()
        self._reset_f1_local(split)

    def _class_support(self, merged: dict[int, dict[str, Any]]) -> tuple[dict[int, int] | None, set[int] | None]:
        """Read per-class ground-truth counts off the rank-merged matching data.

        Args:
            merged: Output of ``distributed_merge_matching_data``.

        Returns:
            ``(support_by_cid, eligible_cids)`` — non-crowd ground-truth instances per ``category_id`` and the ids
            meeting ``min_class_support``; ``(None, None)`` when no floor is set.
        """
        if self._min_class_support <= 0:
            return None, None
        support_by_cid = {int(cid): int(data["total_gt"]) for cid, data in merged.items()}
        return support_by_cid, {cid for cid, n in support_by_cid.items() if n >= self._min_class_support}

    def _warn_if_no_eligible_class(self, trainer: Any, split: str, eligible_cids: set[int] | None) -> None:
        """Warn once per split per fit when no class reaches ``min_class_support``.

        Support comes from the split's fixed ground truth, so the answer is the same on every epoch and for the base
        and EMA tracks. The warning therefore fires here rather than inside each gated-mAP computation, on the
        global-zero rank only, and once per split until the next fit starts.

        Args:
            trainer: The PTL Trainer (used to check ``is_global_zero``).
            split: Metric namespace — ``"val"``, ``"test"``, or ``"train"``.
            eligible_cids: Output of :meth:`_class_support`; ``None`` when no floor is set.
        """
        if eligible_cids is None or eligible_cids or split in self._no_eligible_class_warned:
            return
        self._no_eligible_class_warned.add(split)
        if not getattr(trainer, "is_global_zero", True):
            return
        logger.warning(
            "%s: no class has min_class_support=%d ground-truth instances, so '%s/mAP_50_95_gated' falls back to the "
            "all-class mAP and the F1 sweep (%s/F1, precision, recall) falls back to every class with ground truth",
            split,
            self._min_class_support,
            split,
            split,
        )

    def _gated_map(
        self,
        metrics: dict[str, Any],
        pfx: str,
        eligible: set[int],
        split: str,
        applied: list[bool] | None = None,
    ) -> float:
        """Macro-average AP 50:95 over only the classes clearing the support floor.

        Recomputed from ``map_per_class``, because ``map`` is the mean over every class carrying ground truth. Falls
        back to that all-class ``map`` when no eligible class has a valid per-class AP, so a monitored metric never
        goes NaN. An empty ``eligible`` set is warned about once per split by :meth:`_warn_if_no_eligible_class`; this
        method only warns when eligible classes exist but none produced a valid AP (a backend's ``-1`` sentinel).

        Args:
            metrics: Output of the mAP metric's ``compute()`` (base or EMA).
            pfx: Key prefix selecting the IoU type (``""``, ``"bbox_"`` or ``"segm_"``).
            eligible: Category ids meeting ``min_class_support``.
            split: Metric namespace, used only in the fallback warning.
            applied: Optional list that receives one flag: ``True`` when the returned value is the gated mean,
                ``False`` when it is the all-class fallback.

        Returns:
            Macro AP 50:95 across the eligible classes.
        """
        pc_key = f"{pfx}map_per_class"
        values: list[float] = []
        if eligible and pc_key in metrics and "classes" in metrics:
            classes = metrics["classes"].reshape(-1)
            per_class = metrics[pc_key].reshape(-1)
            # Lengths differ only when per-class AP was off, where the metric returns a single sentinel.
            if len(classes) == len(per_class):
                # -1 is the COCO sentinel for a class with no ground truth in this split.
                values = [float(ap) for cid, ap in zip(classes, per_class) if int(cid) in eligible and float(ap) >= 0]
        if applied is not None:
            applied.append(bool(values))
        if not values:
            if eligible and is_main_process():
                logger.warning(
                    "%s: no valid per-class %smAP for the %d eligible classes, falling back to the all-class value",
                    split,
                    pfx,
                    len(eligible),
                )
            return float(metrics[f"{pfx}map"])
        return float(np.mean(values))

    def _log_gated_map(
        self,
        trainer: Any,
        pl_module: Any,
        split: str,
        metrics: dict[str, Any],
        pfx: str,
        eligible: set[int],
        metric_prefix: str = "",
    ) -> dict[str, float]:
        """Log ``{split}/{metric_prefix}mAP_50_95_gated`` (and the ``segm_`` variant under segmentation).

        Args:
            trainer: The PTL Trainer, whose ``callback_metrics`` receives the gated values for monitors.
            pl_module: The LightningModule used for metric logging.
            split: Metric namespace.
            metrics: Output of the mAP metric's ``compute()`` (base or EMA).
            pfx: Key prefix for bbox metrics when segmentation mode is enabled.
            eligible: Category ids meeting ``min_class_support``.
            metric_prefix: ``"ema_"`` for the EMA track.

        Returns:
            Summary-table entries keyed by label, plus ``"gated applied"``: ``1.0`` when every logged gated value is a
            real gated mean, ``0.0`` when any is the all-class fallback (the console header then says so), and
            ``"gated no valid AP"``: ``1.0`` when that fallback happened although some class reached the floor.
        """
        overall: dict[str, float] = {}
        variants = [(pfx, "", "mAP")]
        if self._use_segm_metrics and "segm_map" in metrics:
            variants.append(("segm_", "segm_", "segm mAP"))
        all_applied = True
        for key_pfx, name_pfx, label in variants:
            applied: list[bool] = []
            gated = self._gated_map(metrics, key_pfx, eligible, split, applied)
            log_key = f"{split}/{metric_prefix}{name_pfx}mAP_50_95_gated"
            pl_module.log(log_key, gated, logger=True, on_step=False, on_epoch=True)
            trainer.callback_metrics[log_key] = torch.tensor(gated)
            self._gated_applied_by_key[log_key] = applied[0]
            all_applied = all_applied and applied[0]
            overall[f"gated {label} 50:95"] = gated
        overall["gated applied"] = float(all_applied)
        # A fallback with eligible classes means they had no valid AP, not that the support floor was unmet.
        overall["gated no valid AP"] = float(not all_applied and bool(eligible))
        return overall

    def _update_agnostic_metric(self, preds: list[dict[str, Tensor]], targets: list[dict[str, Tensor]]) -> None:
        """Feed one batch to the class-agnostic metric, when enabled."""
        if self.map_metric_agnostic is not None:
            # A query selected under several labels is one detection once the labels collapse.
            collapsed_preds = self._keep_best_row_per_query(self._collapse_labels(preds))
            self.map_metric_agnostic.update(collapsed_preds, self._collapse_labels(targets))

    def _reset_agnostic_metric(self) -> None:
        """Clear the class-agnostic metric's state, when enabled."""
        if self.map_metric_agnostic is not None:
            self.map_metric_agnostic.reset()

    def _compute_and_log_agnostic_map(self, trainer: Any, pl_module: Any, split: str) -> dict[str, float]:
        """Compute, log and reset the class-agnostic mAP for a val/test *split*.

        Every rank issues the same collectives here: the has-updates vote, then (if any rank voted yes) the state
        merge. An epoch that accumulated nothing logs no key instead of a ``-1`` sentinel.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            split: Metric namespace — ``"val"`` or ``"test"``.

        Returns:
            Summary-table entries ``"agnostic mAP 50:95"`` / ``"agnostic mAP 50"``; empty when disabled or nothing
            was accumulated.
        """
        metric = self.map_metric_agnostic
        if metric is None:
            return {}
        if not self._any_rank_has_updates(metric, pl_module):
            metric.reset()
            return {}
        metric.merge_distributed_state()
        agnostic_metrics = self._compute_map_metric(trainer, metric)
        metric.reset()
        overall: dict[str, float] = {}
        for name, label, key in (("mAP_50_95_agnostic", "50:95", "map"), ("mAP_50_agnostic", "50", "map_50")):
            pl_module.log(f"{split}/{name}", agnostic_metrics[key], logger=True, on_step=False, on_epoch=True)
            trainer.callback_metrics[f"{split}/{name}"] = agnostic_metrics[key].detach().cpu()
            overall[f"agnostic mAP {label}"] = float(agnostic_metrics[key])
        return overall

    def _reset_f1_local(self, split: str) -> None:
        """Reset the F1 accumulator for a metric split."""
        if split == "train":
            self._f1_train_local = init_matching_accumulator()
        else:
            self._f1_local = init_matching_accumulator()

    def _get_ema_callback(self, trainer: Any) -> Any:
        """Return the EMA callback instance, or ``None`` if not present."""
        for callback in getattr(trainer, "callbacks", []):
            if callable(getattr(callback, "get_ema_model_state_dict", None)):
                return callback
        return None

    def _compute_map_metric(self, trainer: Any, metric: Any) -> dict[str, Any]:
        """Compute a torchmetrics mAP metric while suppressing duplicate terminal summaries under progress bars."""
        if not _has_progress_bar(trainer):
            result: dict[str, Any] = metric.compute()
            return result

        metric_loggers = (logger, logging.getLogger("faster_coco_eval"), logging.getLogger("faster_coco_eval.core"))
        previous_levels = [(metric_logger, metric_logger.level) for metric_logger in metric_loggers]
        try:
            for metric_logger in metric_loggers:
                if metric_logger.getEffectiveLevel() < logging.WARNING:
                    metric_logger.setLevel(logging.WARNING)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                result = metric.compute()
                return result
        finally:
            for metric_logger, previous_level in previous_levels:
                metric_logger.setLevel(previous_level)

    def _prepare_ema_metric(self, trainer: Any) -> None:
        """Ensure ``map_metric_ema`` exists (and is reset) on EVERY rank when EMA is active.

        Driven by the rank-invariant presence of the EMA callback rather than by per-batch state, so any cross-rank
        state merge (via the metric adapter) is issued symmetrically across DDP ranks. Previously
        the metric was created lazily in :meth:`on_validation_batch_end`, so a rank with an empty/uneven shard could
        finish without it, skip the merge/compute path, and deadlock validation (#931 / #449).

        Args:
            trainer: The PTL Trainer.
        """
        self._ema_has_updates = False
        if self._get_ema_callback(trainer) is None:
            self.map_metric_ema = None
            return
        if self.map_metric_ema is None:
            ema_iou_type: Any = ["bbox", "segm"] if self._use_segm_metrics else "bbox"
            self.map_metric_ema = OnePassCocoMeanAveragePrecision(
                iou_type=ema_iou_type,
                class_metrics=self._per_class_ap_enabled,
                max_detection_thresholds=[1, 10, self._max_dets],
                backend=self._eval_backend,
                num_classes=self._num_classes,
                sync_on_compute=False,  # we merge state across ranks ourselves (see map_metric in setup)
            )
        else:
            self.map_metric_ema.reset()

    def _should_compute_ema(self, pl_module: Any) -> bool:
        """Decide — identically on every rank — whether to run the EMA metric ``compute()``.

        Under DDP, ``map_metric_ema.merge_distributed_state()`` issues cross-rank collectives that every rank must
        participate in, or none may — a rank that skips desynchronises the NCCL collective sequence and deadlocks
        validation (#931 / #449).  Each rank votes ``1`` only when its EMA metric exists and received at least
        one batch update this epoch; a cross-rank ``all_reduce(MIN)`` makes the decision unanimous — a single
        rank voting 0 suppresses EMA compute on all ranks.

        Args:
            pl_module: The LightningModule (provides the device for the reduction).

        Returns:
            ``True`` iff every rank both holds an EMA metric object and received at least one batch update this
            epoch, making ``compute()`` safe to run identically on all ranks; ``False`` otherwise (EMA compute
            skipped uniformly on all ranks).
        """
        has_ema = self.map_metric_ema is not None and self._ema_has_updates
        vote = 1 if has_ema else 0
        if is_dist_avail_and_initialized():
            flag = torch.tensor([vote], device=getattr(pl_module, "device", "cpu"))
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            vote = int(flag.item())
        return bool(vote)

    def _get_crowd_regions(self, trainer: Any, split: str) -> dict[int, list[CrowdRegion]]:
        """Return the crowd regions of evaluation *split* keyed by image id, resolving them on first use.

        Read from the split's COCO API (:func:`_split_coco_api`, as the keypoint OKS metric does), so they are the
        regions ``ConvertCoco`` removed from the dataset targets. Datasets without a COCO API (webdataset streams,
        custom datasets), a hand-rolled ``Trainer.validate(module, dataloaders=...)`` run that passes no datamodule at
        all, and annotation files without crowd annotations resolve to an empty mapping, which makes
        :meth:`_convert_targets` a no-op for them.

        Args:
            trainer: The PTL Trainer (provides access to the datamodule).
            split: ``"val"`` or ``"test"``.

        Returns:
            Crowd regions per image id, possibly empty.
        """
        if split not in self._crowd_regions:
            coco_api = _split_coco_api(trainer, split)
            if coco_api is None:
                logger.debug(
                    "No COCO annotations resolved for the %s split; its mAP will not score crowd regions.", split
                )
            self._crowd_regions[split] = crowd_regions_from_coco(coco_api) if coco_api is not None else {}
        return self._crowd_regions[split]

    def _get_or_create_keypoint_oks_metric(self, trainer: Any, split: str) -> MetricKeypointOKS | None:
        """Return the :class:`~rfdetr.evaluation.keypoint_oks.MetricKeypointOKS` for *split*, creating it if needed.

        The metric is created lazily on first access per split and reused across epochs (state is reset
        at epoch boundaries via :meth:`_reset_keypoint_split`).

        Args:
            trainer: The PTL Trainer (provides access to the datamodule).
            split: One of ``"train"``, ``"val"``, ``"val_ema"``, or ``"test"``.

        Returns:
            A :class:`~rfdetr.evaluation.keypoint_oks.MetricKeypointOKS` bound to the split's COCO
            ground-truth, or ``None`` when no dataset is available.
        """
        if split in self._keypoint_oks_metrics:
            return self._keypoint_oks_metrics[split]

        coco_api = _split_coco_api(trainer, split)
        if coco_api is None:
            return None
        metric = MetricKeypointOKS(
            coco_api,
            keypoint_oks_sigmas=self._keypoint_oks_sigmas,
            max_dets=self._max_dets,
        )
        self._keypoint_oks_metrics[split] = metric
        return metric

    def _reset_keypoint_split(self, split: str) -> None:
        """Reset accumulated keypoint predictions for *split*.

        Args:
            split: One of ``"train"``, ``"val"``, ``"val_ema"``, or ``"test"``.
        """
        metric = self._keypoint_oks_metrics.get(split)
        if metric is not None:
            metric.reset()

    def _update_keypoint_oks_metric(self, trainer: Any, outputs: Mapping[str, Any], split: str) -> None:
        """Accumulate batch predictions into the keypoint OKS metric.

        Args:
            trainer: The PTL Trainer.
            outputs: Batch output dict with ``"results"`` and ``"targets"`` keys.
            split: Metric split (``"train"``, ``"val"``, ``"val_ema"``, or ``"test"``).
        """
        if not self._keypoint_mode:
            return

        metric = self._get_or_create_keypoint_oks_metric(trainer, split)
        if metric is None:
            return

        predictions: dict[int, dict[str, Tensor]] = {}
        results = outputs["results"]
        targets = outputs["targets"]
        for result, target in zip(results, targets):
            image_id_tensor = target.get("image_id")
            if image_id_tensor is None:
                continue
            image_id = int(image_id_tensor.item()) if torch.is_tensor(image_id_tensor) else int(image_id_tensor)
            if "keypoints" not in result:
                predictions[image_id] = {}
                continue
            predictions[image_id] = {
                "boxes": result["boxes"].detach().cpu(),
                "scores": result["scores"].detach().cpu(),
                "labels": result["labels"].detach().cpu(),
                "keypoints": result["keypoints"].detach().cpu(),
            }

        # An all-padding batch (see the DistributedSampler filter) arrives with empty results: register the empty
        # update so this rank's metric reports updates and its epoch-end vote does not silence the other ranks.
        if not predictions and results:
            return
        metric.update(predictions)

    def _compute_and_log_keypoint_map(
        self,
        split: str,
        pl_module: Any,
        trainer: Any,
        *,
        log_split: str | None = None,
        metric_prefix: str = "",
    ) -> None:
        """Compute and log OKS keypoint AP/AR metrics when keypoint mode is active.

        Args:
            split: Internal metric split (``"val"``, ``"val_ema"``, ``"train"``, ``"test"``).
            pl_module: The LightningModule used to log scalar metrics.
            trainer: The PTL Trainer (provides ``callback_metrics``).
            log_split: Namespace prefix for logged keys. Defaults to *split*.
            metric_prefix: Optional string prepended to each metric name (e.g. ``"ema_"``).
        """
        metric = self._keypoint_oks_metrics.get(split)
        if not self._keypoint_mode or metric is None:
            return
        # Cross-rank vote before entering compute(): metric.compute() calls
        # synchronize_between_processes() which issues an all_gather collective. If any
        # rank short-circuits here without joining that collective the process group
        # deadlocks. Use the same all_reduce(MIN) pattern as _should_compute_ema.
        has_updates_vote = 1 if metric.has_updates else 0
        if is_dist_avail_and_initialized():
            flag = torch.tensor([has_updates_vote], device=getattr(pl_module, "device", "cpu"))
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            has_updates_vote = int(flag.item())
        if not has_updates_vote:
            return

        log_split = split if log_split is None else log_split
        try:
            stats = metric.compute()
            keypoint_metrics = {
                "keypoint_map_50_95": (OKSKey.MAP, True),
                "keypoint_map_50": (OKSKey.MAP_50, True),
                "keypoint_map_75": (OKSKey.MAP_75, False),
                "keypoint_mAR": (OKSKey.MAR, False),
            }
            for metric_name, (stat_key, prog_bar) in keypoint_metrics.items():
                value = stats.get(stat_key, -1.0)
                if value < 0:
                    continue
                log_key = f"{log_split}/{metric_prefix}{metric_name}"
                pl_module.log(log_key, value, prog_bar=prog_bar, logger=True, on_step=False, on_epoch=True)
                trainer.callback_metrics[log_key] = torch.tensor(value)
        finally:
            metric.reset()

    def _print_ema_only_summary(
        self,
        trainer: Any,
        pl_module: Any,
        split: str,
        pfx: str,
        mar_key: str,
        ema_metrics: dict[str, Any],
        f1_overall: dict[str, float],
        f1_by_cid: dict[int, dict[str, float]],
        support_by_cid: dict[int, int] | None = None,
    ) -> None:
        """Print the Rich summary table from ``ema_metrics`` when it is the epoch's only track with data.

        The normal table/per-class path in :meth:`_compute_and_log` only ever reads from the base
        ``metric`` — when the base model is not evaluated that metric never accumulates a single update (see the
        early-return branch), so that path never runs and no table is ever printed for the entire run,
        even though ``map_metric_ema`` has real per-class data (built with the same ``class_metrics``
        setting as the base metric). Without this, fixing the logged scalars alone leaves the console
        table half of the original "no validation output at all" complaint (#1285) unfixed. Per-class AP is logged
        under both ``ema_`` and primary keys when this is the only validation track, keeping the default namespace
        complete while preserving the explicit EMA namespace.

        Args:
            trainer: The PTL Trainer.
            pl_module: The LightningModule.
            split: Metric namespace — ``"val"`` (the only split that reaches this method).
            pfx: torchmetrics key prefix (``"bbox_"`` when ``iou_type`` is a list, else ``""``).
            mar_key: Prefixed AR metric key for ``self._max_dets``.
            ema_metrics: Raw ``map_metric_ema.compute()`` output, from ``_compute_and_log_ema_metrics``.
            f1_overall: ``{"F1", "Precision", "Recall"}`` from ``_compute_and_log_f1_metrics``; not
                EMA-prefixed by existing design (see ``TrainConfig.eval_base_model`` docstring) since
                ``f1_local`` has no parallel EMA-tracked accumulator.
            f1_by_cid: Per-class F1/precision/recall keyed by ``category_id``, from the same call.
            support_by_cid: Ground-truth instance count keyed by ``category_id``.
        """
        if "classes" in ema_metrics and ema_metrics["classes"].ndim == 0:
            ema_metrics = dict(ema_metrics)
            ema_metrics["classes"] = ema_metrics["classes"].unsqueeze(0)
            for metric_key in list(ema_metrics):
                value = ema_metrics[metric_key]
                if isinstance(value, Tensor) and value.ndim == 0 and "per_class" in metric_key:
                    ema_metrics[metric_key] = value.unsqueeze(0)

        overall_ema: dict[str, float] = {
            "mAP 50:95": float(ema_metrics[f"{pfx}map"]),
            "mAP 50": float(ema_metrics[f"{pfx}map_50"]),
            "mAP 75": float(ema_metrics[f"{pfx}map_75"]),
            f"mAR @{self._max_dets}": float(ema_metrics[mar_key]),
        }
        if self._use_segm_metrics and "segm_map" in ema_metrics:
            overall_ema["segm mAP 50:95"] = float(ema_metrics["segm_map"])
            overall_ema["segm mAP 50"] = float(ema_metrics["segm_map_50"])
        overall_ema.update(f1_overall)
        # Already logged by _compute_and_log_ema_metrics; read back so the fallback warning is not repeated.
        ema_gated_applied = True
        for name_pfx, label in (("", "mAP"), ("segm_", "segm mAP")):
            gated_key = f"{split}/ema_{name_pfx}mAP_50_95_gated"
            gated = trainer.callback_metrics.get(gated_key)
            if self._min_class_support > 0 and gated is not None:
                overall_ema[f"gated {label} 50:95"] = float(gated)
                ema_gated_applied = ema_gated_applied and self._gated_applied_by_key.get(gated_key, True)
        if "gated mAP 50:95" in overall_ema:
            overall_ema["gated applied"] = float(ema_gated_applied)
            has_eligible = support_by_cid is not None and any(
                count >= self._min_class_support for count in support_by_cid.values()
            )
            overall_ema["gated no valid AP"] = float(not ema_gated_applied and has_eligible)

        ar_pc_key = f"{pfx}mar_{self._max_dets}_per_class"
        ar_by_cid: dict[int, float] = {}
        if self._log_per_class_metrics and ar_pc_key in ema_metrics and "classes" in ema_metrics:
            for class_id, ar in zip(ema_metrics["classes"], ema_metrics[ar_pc_key]):
                ar_by_cid[int(class_id)] = float(ar)

        per_class_ema = self._build_per_class_rows(
            metrics=ema_metrics,
            pfx=pfx,
            split=split,
            pl_module=pl_module,
            ar_by_cid=ar_by_cid,
            f1_by_cid=f1_by_cid,
            metric_prefix="ema_",
            support_by_cid=support_by_cid,
        )
        for row in per_class_ema:
            pl_module.log(f"{split}/AP/{row['name']}", row["ap"], logger=True, on_step=False, on_epoch=True)
        self._print_metrics_tables(trainer, "val (ema)", overall_ema, per_class_ema)

    def _build_per_class_rows(
        self,
        metrics: dict[str, Any],
        pfx: str,
        split: str,
        pl_module: Any,
        ar_by_cid: dict[int, float],
        f1_by_cid: dict[int, dict[str, float]],
        metric_prefix: str = "",
        support_by_cid: dict[int, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Build per-class rows and emit per-class AP metrics.

        Args:
            metrics: Output of ``MeanAveragePrecision.compute()``.
            pfx: Key prefix for bbox metrics when segmentation mode is enabled.
            split: Metric namespace (``"val"`` or ``"test"``).
            pl_module: LightningModule used for metric logging.
            ar_by_cid: Per-class AR keyed by ``category_id``.
            f1_by_cid: Per-class F1/precision/recall keyed by ``category_id``.
            metric_prefix: Prepended to the logged key (``f"{split}/{metric_prefix}AP/{name}"``), e.g.
                ``"ema_"`` so per-class EMA AP (see ``_print_ema_only_summary``) never collides with
                the regular track's ``{split}/AP/{name}`` keys.
            support_by_cid: Ground-truth instance count keyed by ``category_id``; adds a ``support`` entry to
                each row when given.

        Returns:
            Per-class rows for table rendering.
        """
        per_class: list[dict[str, Any]] = []
        if not self._log_per_class_metrics:
            return per_class

        pc_key = f"{pfx}map_per_class"
        if pc_key not in metrics or "classes" not in metrics:
            return per_class

        for class_id, ap in zip(metrics["classes"], metrics[pc_key]):
            ap_f = float(ap)
            ar_f = ar_by_cid.get(int(class_id), float("nan"))
            if ap_f < 0 and (ar_f != ar_f or ar_f < 0):  # no ground-truth: skip ghost class
                continue
            idx = int(class_id)
            name = self._cat_id_to_name.get(idx, str(idx))
            pl_module.log(f"{split}/{metric_prefix}AP/{name}", ap)
            row: dict[str, Any] = {"name": name, "ap": ap_f, "ar": ar_f}
            if support_by_cid is not None:
                row["support"] = support_by_cid.get(idx, 0)
            row.update(f1_by_cid.get(idx, {"f1": float("nan"), "precision": float("nan"), "recall": float("nan")}))
            per_class.append(row)
        return per_class

    def _print_metrics_tables(
        self,
        trainer: Any,
        split: str,
        overall: dict[str, float],
        per_class: list[dict[str, Any]],
    ) -> None:
        """Print two tables to the terminal: overall metrics and per-class metrics.

        The overall table is transposed (metrics as columns, one value row) with true merged group-header cells rendered
        via box-drawing characters: ``mAP`` spans sub-columns 50:95 / 50 / 75, ``mAR`` spans ``@N``, and ``F1 sweep``
        spans F1 / Prec / Recall.  The per-class table uses a standard Rich ``Table`` with columns for AP 50:95, AR, F1,
        Prec, Recall.

        Only runs on the global-zero rank to avoid duplicate output in DDP.

        Args:
            trainer: The PTL Trainer (used to check ``is_global_zero``).
            split: ``"val"`` or ``"test"``.
            overall: Ordered mapping of metric label → scalar value.
            per_class: Per-class dicts with keys ``name``, ``ap``, ``ar``,
                ``f1``, ``precision``, ``recall``; skipped when empty.
        """
        if not getattr(trainer, "is_global_zero", True):
            return
        if not _IS_RICH_AVAILABLE:
            self._missing_rich_warning_emitted = _warn_missing_rich_once(self._missing_rich_warning_emitted)
            return

        console = _get_rich_console(trainer)
        current_epoch = int(getattr(trainer, "current_epoch", 0)) + 1
        max_epochs = getattr(trainer, "max_epochs", None)
        epoch_sfx = (
            f" (Epoch {current_epoch}/{max_epochs})"
            if isinstance(max_epochs, int) and max_epochs > 0
            else f" (Epoch {current_epoch})"
        )
        title_pfx = split.capitalize() + epoch_sfx
        overall_rendered = _render_overall_merged(
            title_pfx, overall, self._max_dets, min_class_support=self._min_class_support
        )

        if self._in_notebook:
            # Lazily create an ipywidgets.Output on the first table print so it
            # anchors below the progress bar that is already visible.  Subsequent
            # epochs clear only the widget's isolated slot — the main cell output
            # (and PTL's progress bar) is never touched, so there is no flicker.
            if self._output_widget is None:
                with contextlib.suppress(ImportError):
                    widgets = importlib.import_module("ipywidgets")

                    ipython_display = importlib.import_module("IPython.display")
                    display = cast(Callable[..., Any], getattr(ipython_display, "display"))

                    self._output_widget = widgets.Output()
                    display(self._output_widget)

            if self._output_widget is not None:
                self._output_widget.clear_output(wait=True)
                with self._output_widget:
                    _render_summary_tables(console, title_pfx, overall_rendered, per_class)
                return

            # ipywidgets not installed — fall back to IPython cell-level clear so
            # tables replace each other instead of accumulating across epochs.
            with contextlib.suppress(ImportError):
                ipython_display = importlib.import_module("IPython.display")
                clear_output = cast(Callable[..., Any], getattr(ipython_display, "clear_output"))
                clear_output(wait=True)
            _render_summary_tables(console, title_pfx, overall_rendered, per_class)
            return

        # Print directly through the console.  A second rich.live.Live on the same
        # console as RichProgressBar would silently nest (Live._nested=True) and
        # delegate all refresh() calls to the progress-bar renderable, so metric
        # tables would never appear.  console.print() avoids that nesting issue.
        _render_summary_tables(console, title_pfx, overall_rendered, per_class)

    def _convert_preds(self, preds: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Normalise prediction dicts from ``PostProcess`` for torchmetrics.

        ``PostProcess.forward`` returns masks with shape ``[K, 1, H, W]`` (the extra channel is introduced by
        ``F.interpolate`` which requires 4-D input).  Both ``torchmetrics.MeanAveragePrecision`` and
        ``engine.build_matching_data`` expect ``[K, H, W]``, so squeeze the channel dim when present.

        ``PostProcess.forward`` currently returns ``[K, 1, H, W]`` masks. Keep this callback-local squeeze for metric
        code paths because ``RFDETR.predict`` and other inference-facing callers still consume the 4-D representation
        and apply ``.squeeze(1)`` at their boundary.

        Args:
            preds: Raw per-image prediction dicts from ``PostProcess``.

        Returns:
            Per-image dicts with ``masks`` squeezed to ``[K, H, W]`` when applicable; all other keys are passed through
            unchanged.
        """
        out = []
        for p in preds:
            entry = dict(p)
            if "masks" in entry and entry["masks"].ndim == 4 and entry["masks"].shape[1] == 1:
                entry["masks"] = entry["masks"].squeeze(1)
            out.append(entry)
        return out

    def _convert_targets(
        self,
        targets: list[dict[str, Tensor]],
        preds: list[dict[str, Tensor]] | None = None,
        *,
        crowd_regions: Mapping[int, Sequence[CrowdRegion]] | None = None,
    ) -> list[dict[str, Tensor]]:
        """Convert targets from normalised CxCyWH to absolute xyxy boxes.

        Masks use each prediction's pixel grid when available, avoiding a lossy
        model-resolution -> original-resolution -> mask-head-resolution round trip.

        Crowd regions of a target's ``image_id`` are appended after its own rows with ``iscrowd=1``: the annotation
        box, already in the original-image pixels the converted boxes are in, and, when the target has masks, the
        segmentation decoded from the precomputed RLE :func:`~rfdetr.datasets.coco.crowd_regions_from_coco` built,
        placed on the target's padded canvas like its other ground-truth masks, and resized with them. Decoding
        happens here, per batch, so no crowd mask outlives the batch — at a cost that scales with the batch's crowd
        density, since every crowd-bearing image decodes its own regions again on each pass (twice per batch under
        segmentation with EMA, once per track).

        Args:
            targets: Per-image target dicts with ``boxes`` in normalised
                CxCyWH format and ``orig_size`` as ``[H, W]``.
            preds: Converted per-image predictions. Their mask shapes select the
                target mask grid during segmentation evaluation. When provided,
                ``preds`` must have the same length and order as ``targets``:
                the two are paired positionally 1:1 (``preds[i]`` describes the
                same image as ``targets[i]``).
            crowd_regions: The split's crowd regions keyed by image id (see :meth:`_get_crowd_regions`). Nothing is
                appended when it is ``None`` or empty; a single target without an ``image_id`` loses only its own
                crowd rows, not the rest of the batch's.

        Returns:
            Per-image dicts with ``boxes`` in absolute xyxy, ``labels``, and optionally ``masks`` and ``iscrowd``
            (always present on a target that received crowd rows).
        """
        if preds is not None:
            assert len(preds) == len(targets), (
                f"preds and targets must be positionally paired 1:1; got {len(preds)} preds vs {len(targets)} targets"
            )
        out = []
        # Per target, not per batch: one target without an image_id must lose only its own crowd rows. A batch-wide
        # `all(...)` would silently drop every image's crowd regions, which moves mAP for the whole batch.
        has_image_id = [("image_id" in t) for t in targets]
        add_crowd = bool(crowd_regions) and any(has_image_id)
        # Stack every target's orig_size (plus its image_id when crowd regions are looked up) into one device-to-host
        # synchronization instead of one per target inside the loop (same fix as PostProcess._postprocess_masks).
        image_rows: list[list[int]] = []
        if targets:
            image_info = torch.stack([t["orig_size"] for t in targets])
            if add_crowd:
                image_ids = torch.stack(
                    [
                        torch.as_tensor(t["image_id"], device=image_info.device).reshape(-1)[0]
                        if present
                        else torch.zeros((), device=image_info.device, dtype=image_info.dtype)
                        for t, present in zip(targets, has_image_id)
                    ]
                )
                # The content size (the transformed image before collate padding) places crowd masks on the padded
                # canvas the ground-truth masks were zero-padded to; targets without one are taken as unpadded.
                content_sizes = torch.stack([t.get("size", t["orig_size"]).to(image_info.device) for t in targets])
                image_info = torch.cat(
                    [image_info, image_ids.to(image_info.dtype).unsqueeze(1), content_sizes.to(image_info.dtype)], dim=1
                )
            image_rows = image_info.tolist()
        for index, t in enumerate(targets):
            h, w = image_rows[index][:2]
            regions: Sequence[CrowdRegion] = ()
            if add_crowd and has_image_id[index]:
                assert crowd_regions is not None, "add_crowd is only set when crowd_regions is non-empty"
                regions = crowd_regions.get(int(image_rows[index][2]), ())
            scale = t["boxes"].new_tensor([w, h, w, h])
            boxes = box_cxcywh_to_xyxy(t["boxes"]) * scale
            labels = t["labels"]
            if regions:
                boxes = torch.cat([boxes, boxes.new_tensor([region.box for region in regions])])
                labels = torch.cat([labels, labels.new_tensor([region.label for region in regions])])
            entry: dict[str, Tensor] = {"boxes": boxes, "labels": labels}
            if "masks" in t:
                mask_size = (int(h), int(w))
                # Predicted masks cover the batch's padded canvas, and the collator zero-pads the GT masks to that same
                # canvas (see _pad_target_masks_to_canvas), so resizing both to one grid keeps them aligned, including
                # in mixed-size padded batches (#1893). Crowd masks are placed on that canvas below.
                if preds is not None and "masks" in preds[index]:
                    pred_mask_shape = preds[index]["masks"].shape
                    mask_size = (int(pred_mask_shape[-2]), int(pred_mask_shape[-1]))
                masks = resize_masks_nearest(t["masks"].bool(), mask_size)
                if regions:
                    # Resized on the host first: the decoded crowd masks are at original-image resolution, so moving
                    # them to device before downsampling transfers a grid the metric never sees.
                    crowd_masks = convert_coco_poly_to_mask([region.segmentation for region in regions], int(h), int(w))
                    crowd_masks = _place_on_canvas(
                        crowd_masks.bool(),
                        (int(image_rows[index][3]), int(image_rows[index][4])),
                        (int(t["masks"].shape[-2]), int(t["masks"].shape[-1])),
                    )
                    crowd_masks = resize_masks_nearest(crowd_masks, mask_size).to(masks.device)
                    masks = torch.cat([masks, crowd_masks])
                entry["masks"] = masks
            if regions:
                iscrowd = t["iscrowd"] if "iscrowd" in t else torch.zeros_like(t["labels"])
                entry["iscrowd"] = torch.cat([iscrowd, iscrowd.new_ones(len(regions))])
            elif "iscrowd" in t:
                entry["iscrowd"] = t["iscrowd"]
            out.append(entry)
        return out

    @staticmethod
    def _keep_best_row_per_query(preds: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Copy prediction dicts keeping, for every decoder query, only its highest-scoring row.

        ``PostProcess`` ranks query/class pairs, so one query can be selected under several labels and reaches the
        callback as rows with one box and different scores. With the labels collapsed those rows are repeats of one
        detection, and all but the first would count as false positives. Rows are matched by the ``query_indices``
        ``PostProcess`` returns, not by box: two queries whose boxes coincide (for example both clamped to the same
        image corner) stay two detections. Rows keep their order; a score tie keeps the earlier row. Queries the
        repeats pushed out of the top-k are not recovered. The cost is one sort per image, linear in memory.

        Agnostic rows are therefore a subset of the class-aware top-``num_select`` selection: ``PostProcess`` keeps
        ``num_select`` flattened query x class pairs before this deduplication, and a query displaced by another query's
        extra labels is never added back. When one query claims several of those pairs, fewer than ``num_select``
        distinct queries remain, so the agnostic recall, and with it the agnostic AP, can read lower than a selection
        made directly over queries would give.

        Args:
            preds: Per-image prediction dicts with ``scores`` and ``query_indices``; not mutated.

        Returns:
            Per-image dicts with every per-detection tensor filtered to the kept rows.

        Raises:
            KeyError: If a prediction dict has no ``query_indices``, which every ``PostProcess`` result carries.

        Examples:
            >>> import torch
            >>> preds = [{"scores": torch.tensor([0.4, 0.9, 0.8]), "query_indices": torch.tensor([5, 5, 2])}]
            >>> COCOEvalCallback._keep_best_row_per_query(preds)[0]["query_indices"].tolist()
            [5, 2]
        """
        out = []
        for pred in preds:
            if "query_indices" not in pred:
                raise KeyError(
                    "class-agnostic evaluation needs the 'query_indices' of every prediction row, which "
                    "rfdetr.models.PostProcess returns; a custom postprocess must return them too."
                )
            scores, queries = pred["scores"], pred["query_indices"]
            count = scores.shape[0]
            if count < 2:
                out.append(dict(pred))
                continue
            # Highest score first, earlier row first on a tie; a stable sort by query then groups each query's rows
            # in that order, so the first row of every group is the one to keep.
            order = torch.argsort(scores, descending=True, stable=True)
            order = order[torch.argsort(queries[order], stable=True)]
            sorted_queries = queries[order]
            first_of_query = torch.ones(count, dtype=torch.bool, device=scores.device)
            first_of_query[1:] = sorted_queries[1:] != sorted_queries[:-1]
            keep = torch.zeros(count, dtype=torch.bool, device=scores.device)
            keep[order[first_of_query]] = True
            out.append(
                {
                    key: value[keep] if isinstance(value, Tensor) and value.shape[:1] == (count,) else value
                    for key, value in pred.items()
                }
            )
        return out

    @staticmethod
    def _collapse_labels(items: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Copy detection or target dicts with every label rewritten to class 0.

        Only the keys the bbox metric reads are carried over, so masks are dropped. The originals are rebuilt rather
        than mutated because other accumulators read the same dicts.

        Args:
            items: Per-image prediction or target dicts.

        Returns:
            Per-image dicts holding ``boxes``, zeroed ``labels``, and ``scores`` / ``iscrowd`` / ``query_indices``
            where the source had them.

        Examples:
            >>> import torch
            >>> items = [{"boxes": torch.zeros(2, 4), "labels": torch.tensor([3, 7]), "masks": torch.zeros(2, 4, 4)}]
            >>> collapsed = COCOEvalCallback._collapse_labels(items)
            >>> collapsed[0]["labels"].tolist(), sorted(collapsed[0])
            ([0, 0], ['boxes', 'labels'])
        """
        out = []
        for item in items:
            entry: dict[str, Tensor] = {"boxes": item["boxes"], "labels": torch.zeros_like(item["labels"])}
            for key in ("scores", "iscrowd", "query_indices"):
                if key in item:
                    entry[key] = item[key]
            out.append(entry)
        return out
