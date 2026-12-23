# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Lightning callback for confusion matrix accumulation, logging, and export."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from numpy.typing import NDArray
from pytorch_lightning import Callback
from supervision import ConfusionMatrix
from supervision.metrics.core import MetricTarget
from torch.utils.data import DistributedSampler

from rfdetr.datasets.coco import CrowdRegion, crowd_regions_from_coco
from rfdetr.evaluation.confusion_matrix import (
    compute_batch_confusion_matrix,
    print_confusion_matrix_table,
    resolve_confusion_matrix_classes,
    save_confusion_matrix_json,
    save_confusion_matrix_plot,
    validate_confusion_matrix_thresholds,
)
from rfdetr.training.callbacks.coco_eval import _split_coco_api
from rfdetr.utilities.distributed import is_dist_avail_and_initialized
from rfdetr.utilities.logger import get_logger

logger = get_logger()


class ConfusionMatrixCallback(Callback):
    """Accumulate predictions and targets during validation/test and generate a confusion matrix.

    Designed for :meth:`rfdetr.detr.RFDETR.evaluate` (and compatible with any PTL ``validate``/``test`` loop).
    Accumulates the ``(num_classes + 1, num_classes + 1)`` matrix incrementally per batch in ``int64``, reduces
    counts across DDP ranks at epoch end, exposes the resulting :class:`supervision.ConfusionMatrix` on
    ``self.confusion_matrix``, optionally prints a Rich summary table, and writes ``confusion_matrix_<split>.png``,
    ``confusion_matrix_<split>_normalized.png`` (when ``matplotlib`` is installed), and
    ``confusion_matrix_<split>.json`` to ``output_dir`` on global rank zero.

    Args:
        output_dir: Directory where confusion matrix outputs are written when ``save_outputs=True``.
        conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.
        segmentation: When ``True`` and masks are present, match using mask IoU instead of box IoU.
        save_outputs: Whether to save PNG/JSON files into ``output_dir``.
        print_table: Whether to print the confusion matrix table to the terminal.
        fallback_class_names: Optional fallback class names if the DataModule exposes none.
        num_classes: Optional fallback class count if neither DataModule nor ``fallback_class_names`` provides names.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path | None = None,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        segmentation: bool = False,
        save_outputs: bool = True,
        print_table: bool = True,
        fallback_class_names: Sequence[str] | None = None,
        num_classes: int | None = None,
    ) -> None:
        super().__init__()
        validated_conf, validated_iou = validate_confusion_matrix_thresholds(conf_threshold, iou_threshold)
        self._output_dir = Path(output_dir) if output_dir is not None else None
        self._conf_threshold = validated_conf
        self._iou_threshold = validated_iou
        self._segmentation = bool(segmentation)
        self._save_outputs = bool(save_outputs)
        self._print_table = bool(print_table)
        self._fallback_class_names = list(fallback_class_names) if fallback_class_names is not None else None
        self._num_classes: int | None = (
            int(num_classes)
            if isinstance(num_classes, numbers.Integral) and not isinstance(num_classes, bool)
            else None
        )

        self._keypoint_mode: bool = False
        self._use_masks: bool = self._segmentation
        self._saw_masks: bool = False
        self._classes: list[str] = []
        self._id_to_index: dict[int, int] = {}
        self._matrix: NDArray[np.int64] = np.zeros((1, 1), dtype=np.int64)
        self._eval_padding: dict[int, tuple[int, int, int]] = {}
        self._eval_samples_seen: dict[int, int] = {}
        self._crowd_regions: dict[str, dict[int, list[CrowdRegion]]] = {}

        self.confusion_matrix: ConfusionMatrix | None = None

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Detect keypoint mode from the model configuration before evaluation starts."""
        model_config = getattr(pl_module, "model_config", None)
        self._keypoint_mode = bool(getattr(model_config, "use_grouppose_keypoints", False))
        if self._num_classes is None and model_config is not None:
            raw_num_classes = getattr(model_config, "num_classes", None)
            if isinstance(raw_num_classes, numbers.Integral) and not isinstance(raw_num_classes, bool):
                self._num_classes = int(raw_num_classes)
        self._use_masks = self._segmentation and not self._keypoint_mode
        self._crowd_regions = {}

    @staticmethod
    def _extract_coco_category_map(dataset: Any) -> dict[int, str]:
        """Extract a ``label_id -> class_name`` mapping from a dataset's COCO object if present."""
        coco = getattr(dataset, "coco", None)
        if coco is None:
            return {}
        cats = getattr(coco, "cats", None)
        if not isinstance(cats, Mapping) or not cats:
            return {}

        label2cat = getattr(coco, "label2cat", None)
        if isinstance(label2cat, Mapping) and label2cat:
            resolved: dict[int, str] = {}
            for label_id, cat_id in label2cat.items():
                cat_info = cats.get(cat_id)
                if isinstance(cat_info, Mapping) and "name" in cat_info:
                    resolved[int(label_id)] = str(cat_info["name"])
            if resolved:
                return resolved

        return {
            int(cat_id): str(cat_info["name"])
            for cat_id, cat_info in cats.items()
            if isinstance(cat_info, Mapping) and "name" in cat_info
        }

    def _resolve_class_mapping(self, trainer: Any, split: str) -> tuple[list[str], dict[int, int]]:
        """Resolve ordered class names and dense ``label_id -> matrix_index`` map for the active split."""
        datamodule = getattr(trainer, "datamodule", None)
        cat_id_to_name: dict[int, str] = {}

        if datamodule is not None:
            attr_order = ("_dataset_test", "_dataset_val") if split == "test" else ("_dataset_val", "_dataset_test")
            for attr_name in attr_order:
                dataset = getattr(datamodule, attr_name, None)
                if dataset is not None:
                    cat_id_to_name = self._extract_coco_category_map(dataset)
                    if cat_id_to_name:
                        break

            if not cat_id_to_name:
                dm_class_names = getattr(datamodule, "class_names", None)
                if isinstance(dm_class_names, Sequence) and not isinstance(dm_class_names, (str, bytes)):
                    if len(dm_class_names) > 0:
                        cat_id_to_name = {idx: str(name) for idx, name in enumerate(dm_class_names)}

        if not cat_id_to_name and self._fallback_class_names:
            cat_id_to_name = {idx: str(name) for idx, name in enumerate(self._fallback_class_names)}

        return resolve_confusion_matrix_classes(cat_id_to_name, num_classes=self._num_classes)

    def _reset_padding_filter(self, dataloaders: Any) -> None:
        """Record DistributedSampler padding rules so repeated padding indices are skipped."""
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
        """Return per-sample keep flags excluding trailing DistributedSampler padding repeats."""
        first = self._eval_samples_seen.get(dataloader_idx, 0)
        self._eval_samples_seen[dataloader_idx] = first + count
        padding = self._eval_padding.get(dataloader_idx)
        if padding is None:
            return [True] * count
        rank, num_replicas, dataset_len = padding
        return [rank + (first + offset) * num_replicas < dataset_len for offset in range(count)]

    @staticmethod
    def _sync_xla_metric_inputs(pl_module: Any) -> None:
        """Materialize lazy XLA tensors once per batch before transferring predictions to CPU."""
        if getattr(getattr(pl_module, "device", None), "type", None) != "xla":
            return
        import torch_xla  # type: ignore[import-not-found]

        torch_xla.sync(wait=True)

    def _start_eval_epoch(self, trainer: Any, split: str) -> None:
        """Initialize accumulator state for a validation or test pass."""
        self.confusion_matrix = None
        self._saw_masks = False
        if self._keypoint_mode:
            return

        self._classes, self._id_to_index = self._resolve_class_mapping(trainer, split)
        matrix_size = len(self._classes) + 1
        self._matrix = np.zeros((matrix_size, matrix_size), dtype=np.int64)
        dataloaders = getattr(trainer, "test_dataloaders" if split == "test" else "val_dataloaders", None)
        self._reset_padding_filter(dataloaders)

    def _get_crowd_regions(self, trainer: Any, split: str) -> dict[int, list[CrowdRegion]]:
        """Return crowd regions for *split* keyed by ``image_id``, resolved once per split."""
        if split not in self._crowd_regions:
            coco_api = _split_coco_api(trainer, split)
            self._crowd_regions[split] = crowd_regions_from_coco(coco_api) if coco_api is not None else {}
        return self._crowd_regions[split]

    @staticmethod
    def _crop_masks_for_geometry(
        preds: Sequence[Mapping[str, Any]],
        targets: Sequence[Mapping[str, Any]],
        mask_geometry: Any,
    ) -> list[Mapping[str, Any]]:
        """Crop padded target masks to each sample's content extent when ``mask_geometry`` is present."""
        if mask_geometry is None:
            return list(targets)

        adjusted: list[Mapping[str, Any]] = []
        for index, target in enumerate(targets):
            if "masks" not in target:
                adjusted.append(target)
                continue
            content_height, content_width = mask_geometry.content_sizes[index]
            target_masks = target["masks"][:, :content_height, :content_width]
            if mask_geometry.native_grid is not None and "masks" in preds[index]:
                pred_mask_shape = preds[index]["masks"].shape
                mask_h, mask_w = int(pred_mask_shape[-2]), int(pred_mask_shape[-1])
                canvas_height, canvas_width = mask_geometry.canvas_size
                grid_height, grid_width = mask_geometry.native_grid
                rows = torch.arange(mask_h, device="cpu") * canvas_height // grid_height
                cols = torch.arange(mask_w, device="cpu") * canvas_width // grid_width
                target_masks = target_masks.index_select(-2, rows.to(target_masks.device)).index_select(
                    -1, cols.to(target_masks.device)
                )
            adjusted.append({**target, "masks": target_masks})
        return adjusted

    def _accumulate_batch(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        *,
        split: str,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate confusion matrix counts from a single validation/test step output."""
        if self._keypoint_mode or not self._classes or not isinstance(outputs, Mapping):
            return

        preds = outputs.get("results")
        targets = outputs.get("targets")
        if not isinstance(preds, Sequence) or not isinstance(targets, Sequence) or not preds:
            return

        self._sync_xla_metric_inputs(pl_module)

        mask_geometry = outputs.get("mask_geometry")
        keep_mask = self._next_real_sample_mask(len(preds), dataloader_idx)
        if not all(keep_mask):
            preds = [pred for pred, keep in zip(preds, keep_mask) if keep]
            targets = [target for target, keep in zip(targets, keep_mask) if keep]
            if mask_geometry is not None:
                mask_geometry = mask_geometry._replace(
                    content_sizes=[
                        size for size, keep in zip(mask_geometry.content_sizes, keep_mask, strict=True) if keep
                    ]
                )
            if not preds:
                return

        if self._use_masks and any("masks" in pred and "masks" in target for pred, target in zip(preds, targets)):
            self._saw_masks = True
            targets = self._crop_masks_for_geometry(preds, targets, mask_geometry)

        crowd_map = self._get_crowd_regions(trainer, split)
        batch_crowd_regions: list[Sequence[CrowdRegion]] | None = None
        if crowd_map:
            batch_crowd_regions = []
            for target in targets:
                image_id_value = target.get("image_id")
                if image_id_value is None:
                    batch_crowd_regions.append(())
                else:
                    image_id = (
                        int(image_id_value.detach().cpu().reshape(-1)[0].item())
                        if torch.is_tensor(image_id_value)
                        else int(image_id_value)
                    )
                    batch_crowd_regions.append(crowd_map.get(image_id, ()))

        batch_matrix = compute_batch_confusion_matrix(
            preds,
            targets,
            classes=self._classes,
            id_to_index=self._id_to_index,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            use_masks=self._use_masks,
            crowd_regions=batch_crowd_regions,
        )
        self._matrix += batch_matrix.astype(np.int64, copy=False)

    def _finalize_eval_epoch(self, trainer: Any, pl_module: Any, split: str) -> None:
        """All-reduce counts across ranks, build ConfusionMatrix, print table, and write outputs."""
        if self._keypoint_mode or not self._classes:
            self.confusion_matrix = None
            return

        matrix_int64 = self._matrix.copy()
        if is_dist_avail_and_initialized():
            device = getattr(pl_module, "device", torch.device("cpu"))
            reduce_tensor = torch.as_tensor(matrix_int64, dtype=torch.int64, device=device)
            dist.all_reduce(reduce_tensor, op=dist.ReduceOp.SUM)
            matrix_int64 = reduce_tensor.detach().cpu().numpy()

        metric_target = MetricTarget.MASKS if self._use_masks and self._saw_masks else MetricTarget.BOXES
        confusion_matrix = ConfusionMatrix(
            matrix=matrix_int64.astype(np.int32, copy=False),
            classes=list(self._classes),
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            metric_target=metric_target,
        )
        self.confusion_matrix = confusion_matrix

        if not getattr(trainer, "is_global_zero", True):
            return

        if self._print_table:
            print_confusion_matrix_table(confusion_matrix, trainer=trainer, split=split)

        if self._save_outputs and self._output_dir is not None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            saved_files: list[str] = []

            json_path = save_confusion_matrix_json(
                confusion_matrix,
                self._output_dir / f"confusion_matrix_{split}.json",
                split=split,
            )
            saved_files.append(json_path.name)

            counts_title = (
                f"{split.capitalize()} Confusion Matrix "
                f"(conf>={self._conf_threshold:.2f}, iou>{self._iou_threshold:.2f})"
            )
            plot_path = save_confusion_matrix_plot(
                confusion_matrix,
                self._output_dir / f"confusion_matrix_{split}.png",
                normalize=False,
                title=counts_title,
            )
            if plot_path is not None:
                saved_files.append(plot_path.name)
                normalized_title = (
                    f"{split.capitalize()} Confusion Matrix (Normalized, "
                    f"conf>={self._conf_threshold:.2f}, iou>{self._iou_threshold:.2f})"
                )
                normalized_plot_path = save_confusion_matrix_plot(
                    confusion_matrix,
                    self._output_dir / f"confusion_matrix_{split}_normalized.png",
                    normalize=True,
                    title=normalized_title,
                )
                if normalized_plot_path is not None:
                    saved_files.append(normalized_plot_path.name)

            logger.info(
                "Saved confusion matrix outputs to %s (%s).",
                self._output_dir,
                ", ".join(saved_files),
            )

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        """Prepare state at the beginning of a validation run."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._start_eval_epoch(trainer, split="val")

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset accumulator state at the start of each validation epoch."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._start_eval_epoch(trainer, split="val")

    def on_validation_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate validation batch predictions into the confusion matrix."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._accumulate_batch(trainer, pl_module, outputs, split="val", dataloader_idx=dataloader_idx)

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Finalize and export the validation confusion matrix."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._finalize_eval_epoch(trainer, pl_module, split="val")

    def on_test_start(self, trainer: Any, pl_module: Any) -> None:
        """Prepare state at the beginning of a test run."""
        self._start_eval_epoch(trainer, split="test")

    def on_test_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset accumulator state at the start of each test epoch."""
        self._start_eval_epoch(trainer, split="test")

    def on_test_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Any,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Accumulate test batch predictions into the confusion matrix."""
        self._accumulate_batch(trainer, pl_module, outputs, split="test", dataloader_idx=dataloader_idx)

    def on_test_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Finalize and export the test confusion matrix."""
        self._finalize_eval_epoch(trainer, pl_module, split="test")
