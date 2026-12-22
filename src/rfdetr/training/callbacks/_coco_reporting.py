# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Table printing and COCO-format conversion methods of the evaluation callback."""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
from torch import Tensor

from rfdetr.datasets.coco import CrowdRegion, convert_coco_poly_to_mask
from rfdetr.evaluation.matching import (
    resize_masks_nearest,
)
from rfdetr.models.postprocess import _EvalMaskGeometry
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from rfdetr.utilities.console import (
    _IS_RICH_AVAILABLE,
    _get_rich_console,
    _render_overall_merged,
    _render_summary_tables,
)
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


class _CocoReportingMixin:
    """Printing and conversion methods of :class:`~rfdetr.training.callbacks.coco_eval.COCOEvalCallback`."""

    if TYPE_CHECKING:
        _max_dets: int
        _log_per_class_metrics: bool
        _min_class_support: int
        _use_segm_metrics: bool
        _cat_id_to_name: dict[int, str]
        _gated_applied_by_key: dict[str, bool]
        _in_notebook: bool
        _missing_rich_warning_emitted: bool
        _output_widget: Any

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
        mask_geometry: _EvalMaskGeometry | None = None,
    ) -> list[dict[str, Tensor]]:
        """Convert targets from normalised CxCyWH to absolute xyxy boxes.

        Masks use each prediction's pixel grid when available, avoiding a lossy
        model-resolution -> original-resolution -> mask-head-resolution round trip.

        Crowd regions of a target's ``image_id`` are appended after its own rows with ``iscrowd=1``: the annotation
        box, already in the original-image pixels the converted boxes are in, and, when the target has masks, the
        segmentation decoded from the precomputed RLE :func:`~rfdetr.datasets.coco.crowd_regions_from_coco` built
        and sampled on the same content grid as the regular masks. Decoding happens per batch so no crowd mask
        outlives the batch. The cost scales with the batch's crowd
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
            mask_geometry: Actual content extents and optional native head grid when the batch was padded.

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
                image_info = torch.cat([image_info, image_ids.to(image_info.dtype).unsqueeze(1)], dim=1)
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
                if preds is not None and "masks" in preds[index]:
                    pred_mask_shape = preds[index]["masks"].shape
                    mask_size = (int(pred_mask_shape[-2]), int(pred_mask_shape[-1]))
                target_masks = t["masks"]
                rows = cols = None
                if mask_geometry is not None:
                    content_height, content_width = mask_geometry.content_sizes[index]
                    target_masks = target_masks[:, :content_height, :content_width]
                    if mask_geometry.native_grid is not None and preds is not None and "masks" in preds[index]:
                        # Gather the retained head cells at the same canvas scale as the uncropped head grid.
                        canvas_height, canvas_width = mask_geometry.canvas_size
                        grid_height, grid_width = mask_geometry.native_grid
                        rows = torch.arange(mask_size[0], device="cpu") * canvas_height // grid_height
                        cols = torch.arange(mask_size[1], device="cpu") * canvas_width // grid_width
                        target_masks = target_masks.index_select(-2, rows.to(target_masks.device)).index_select(
                            -1, cols.to(target_masks.device)
                        )
                masks = resize_masks_nearest(target_masks.bool(), mask_size)
                if regions:
                    # Resized on the host first: the decoded crowd masks are at original-image resolution, so moving
                    # them to device before downsampling transfers a grid the metric never sees.
                    crowd_masks = convert_coco_poly_to_mask([region.segmentation for region in regions], int(h), int(w))
                    if rows is not None and cols is not None:
                        crowd_masks = resize_masks_nearest(crowd_masks.bool(), (content_height, content_width))
                        crowd_masks = crowd_masks.index_select(-2, rows).index_select(-1, cols)
                    crowd_masks = resize_masks_nearest(crowd_masks.bool(), mask_size).to(masks.device)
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
            >>> _CocoReportingMixin._keep_best_row_per_query(preds)[0]["query_indices"].tolist()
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
            >>> collapsed = _CocoReportingMixin._collapse_labels(items)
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
