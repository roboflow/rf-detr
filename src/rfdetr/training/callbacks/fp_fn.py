# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""FPFNVisualizationCallback — save side-by-side FP/FN comparison images during evaluation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
from PIL import Image
from pytorch_lightning import Callback
from torch import Tensor
from torch.utils.data import DistributedSampler

from rfdetr.datasets.coco import CrowdRegion, convert_coco_poly_to_mask, crowd_regions_from_coco
from rfdetr.datasets.save_grids import denormalize_for_display
from rfdetr.evaluation.fp_fn import match_image_fp_fn, validate_fp_fn_thresholds
from rfdetr.evaluation.matching import resize_masks_nearest
from rfdetr.training.callbacks.coco_eval import _split_coco_api
from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy
from rfdetr.utilities.distributed import is_dist_avail_and_initialized
from rfdetr.utilities.exif import exif_orientation, upright_image
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.tensors import NestedTensor
from rfdetr.visualize.fp_fn import save_fp_fn_comparison

logger = get_logger()

_SPLIT_DATASET_ATTRS: dict[str, tuple[str, ...]] = {
    "test": ("_dataset_test", "_dataset_val", "_dataset_train"),
    "val": ("_dataset_val", "_dataset_test", "_dataset_train"),
}


def _sanitize_stem(raw_name: str) -> str:
    """Turn an image path or stem into a safe single-component filename stem."""
    stem = Path(raw_name).stem.replace("/", "_").replace("\\", "_").strip()
    return stem or "image"


class FPFNVisualizationCallback(Callback):
    """Save side-by-side Ground Truth vs Prediction visualizations for FP and FN samples.

    For each evaluated sample that contains at least one false positive (at or above ``conf_threshold``)
    or false negative, writes a side-by-side comparison PNG into ``output_dir/<split>/false_positive``
    and/or ``output_dir/<split>/false_negative``:

    - ``<split>/false_positive/``: left panel is Ground Truth; right panel is Prediction with FP boxes
      highlighted in red.
    - ``<split>/false_negative/``: left panel is Ground Truth with FN boxes highlighted in orange;
      right panel is Prediction.

    Args:
        output_dir: Root evaluation output directory. ``<split>/false_positive`` and
            ``<split>/false_negative`` subdirectories are created beneath it.
        split: Evaluation split subdirectory name (``"test"`` or ``"val"``). Updated automatically
            to ``"test"`` on test hooks and ``"val"`` on validation hooks.
        conf_threshold: Minimum prediction confidence threshold in ``[0.0, 1.0]``.
        iou_threshold: Minimum IoU overlap threshold in ``[0.0, 1.0]``.
        segmentation: When ``True`` and masks are available, match using mask IoU instead of box IoU.
        fallback_class_names: Optional fallback class names when the DataModule exposes none.
    """

    def __init__(
        self,
        *,
        output_dir: str | Path,
        split: Literal["test", "val"] = "test",
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        segmentation: bool = False,
        fallback_class_names: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        if split not in ("test", "val"):
            raise ValueError(f"split must be 'test' or 'val', got {split!r}.")
        validated_conf, validated_iou = validate_fp_fn_thresholds(conf_threshold, iou_threshold)
        self._output_dir = Path(output_dir)
        self._split: Literal["test", "val"] = split
        self._conf_threshold = validated_conf
        self._iou_threshold = validated_iou
        self._segmentation = bool(segmentation)
        self._fallback_class_names = list(fallback_class_names) if fallback_class_names is not None else []

        self._use_segm_matching: bool = self._segmentation
        self._cat_id_to_name: dict[int, str] = {}
        self._crowd_regions: dict[str, dict[int, list[CrowdRegion]]] = {}
        self._image_paths_by_id: dict[int, Path] = {}
        self._output_stems_by_id: dict[int, str] = {}
        self._used_stems: set[str] = set()
        self._sample_counter: int = 0
        self._eval_padding: dict[int, tuple[int, int, int]] = {}
        self._eval_samples_seen: dict[int, int] = {}

        self.fp_count: int = 0
        self.fn_count: int = 0

    @property
    def split_dir(self) -> Path:
        """Split output directory containing ``false_positive/`` and ``false_negative/``."""
        return self._output_dir / self._split

    @property
    def fp_dir(self) -> Path:
        """Output directory for false-positive comparison images."""
        return self.split_dir / "false_positive"

    @property
    def fn_dir(self) -> Path:
        """Output directory for false-negative comparison images."""
        return self.split_dir / "false_negative"

    # ------------------------------------------------------------------
    # PTL lifecycle hooks
    # ------------------------------------------------------------------

    def setup(self, trainer: Any, pl_module: Any, stage: str) -> None:
        """Configure segmentation matching mode and clear cached crowd metadata."""
        model_config = getattr(pl_module, "model_config", None)
        use_grouppose_keypoints = (
            getattr(model_config, "use_grouppose_keypoints", False) if model_config is not None else False
        )
        self._use_segm_matching = self._segmentation and use_grouppose_keypoints is not True
        self._crowd_regions = {}

    def on_validation_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve class names and image paths before a validation run."""
        self._split = "val"
        self._resolve_class_names(trainer)
        self._index_dataset_images(trainer, split="val")

    def on_test_start(self, trainer: Any, pl_module: Any) -> None:
        """Resolve class names and image paths before a test run."""
        self._split = "test"
        self._resolve_class_names(trainer)
        self._index_dataset_images(trainer, split="test")

    def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset per-epoch counters and padding filter for validation."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._split = "val"
        self._reset_epoch_state(getattr(trainer, "val_dataloaders", None))

    def on_test_epoch_start(self, trainer: Any, pl_module: Any) -> None:
        """Reset per-epoch counters and padding filter for testing."""
        self._split = "test"
        self._reset_epoch_state(getattr(trainer, "test_dataloaders", None))

    def on_validation_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Match validation batch predictions against ground truth and write FP/FN comparisons."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._process_batch(trainer, pl_module, outputs, batch, dataloader_idx, split="val")

    def on_test_batch_end(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Match test batch predictions against ground truth and write FP/FN comparisons."""
        self._process_batch(trainer, pl_module, outputs, batch, dataloader_idx, split="test")

    def on_validation_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Finalize validation FP/FN counts and log output directories."""
        if getattr(trainer, "sanity_checking", False):
            return
        self._finalize_epoch(trainer, pl_module, split="val")

    def on_test_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        """Finalize test FP/FN counts and log output directories."""
        self._finalize_epoch(trainer, pl_module, split="test")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _reset_epoch_state(self, dataloaders: Any) -> None:
        """Reset epoch counters, used filename stems, and DDP padding state."""
        self.fp_count = 0
        self.fn_count = 0
        self._used_stems = set()
        self._sample_counter = 0
        self._reset_padding_filter(dataloaders)

    def _resolve_class_names(self, trainer: Any) -> None:
        """Build the ``label_id -> name`` mapping from the DataModule or fallback names."""
        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is not None:
            for attr in _SPLIT_DATASET_ATTRS.get(self._split, ("_dataset_test", "_dataset_val", "_dataset_train")):
                dataset = getattr(datamodule, attr, None)
                if dataset is None:
                    continue
                coco = getattr(dataset, "coco", None)
                if coco is not None and hasattr(coco, "cats"):
                    label2cat = getattr(coco, "label2cat", None) or getattr(dataset, "label2cat", None)
                    if label2cat:
                        self._cat_id_to_name = {
                            int(label): str(coco.cats[cat_id]["name"])
                            for label, cat_id in label2cat.items()
                            if cat_id in coco.cats
                        }
                    else:
                        self._cat_id_to_name = {
                            int(cat_id): str(info["name"]) for cat_id, info in coco.cats.items()
                        }
                    if self._cat_id_to_name:
                        return
            dataset_names = getattr(datamodule, "class_names", None)
            if isinstance(dataset_names, Sequence) and not isinstance(dataset_names, (str, bytes)):
                self._cat_id_to_name = {idx: str(name) for idx, name in enumerate(dataset_names)}
                if self._cat_id_to_name:
                    return
        if self._fallback_class_names:
            self._cat_id_to_name = {idx: str(name) for idx, name in enumerate(self._fallback_class_names)}

    def _index_dataset_images(self, trainer: Any, *, split: str) -> None:
        """Map dataset ``image_id`` values to source image paths and unique filename stems."""
        self._image_paths_by_id = {}
        self._output_stems_by_id = {}

        datamodule = getattr(trainer, "datamodule", None)
        if datamodule is None:
            return
        dataset = None
        for attr in _SPLIT_DATASET_ATTRS.get(split, ("_dataset_test", "_dataset_val", "_dataset_train")):
            candidate = getattr(datamodule, attr, None)
            if candidate is not None:
                dataset = candidate
                break
        if dataset is None:
            return

        coco = getattr(dataset, "coco", None)
        root_value = getattr(dataset, "root", None)
        if coco is None or not hasattr(coco, "imgs") or not root_value:
            return

        dataset_root = Path(root_value)
        raw_stems: dict[int, str] = {}
        for raw_id, info in coco.imgs.items():
            image_id = int(raw_id)
            file_name = info.get("file_name") if isinstance(info, Mapping) else None
            if not file_name:
                continue
            self._image_paths_by_id[image_id] = dataset_root / str(file_name)
            raw_stems[image_id] = _sanitize_stem(str(file_name))

        stem_counts = Counter(raw_stems.values())
        for image_id, stem in raw_stems.items():
            if stem_counts[stem] > 1:
                self._output_stems_by_id[image_id] = f"{stem}_{image_id}"
            else:
                self._output_stems_by_id[image_id] = stem

    def _reset_padding_filter(self, dataloaders: Any) -> None:
        """Derive DistributedSampler padding rules so repeated padding samples are skipped."""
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
        """Return whether each of the next ``count`` samples is a real image rather than DDP padding."""
        first = self._eval_samples_seen.get(dataloader_idx, 0)
        self._eval_samples_seen[dataloader_idx] = first + count
        padding = self._eval_padding.get(dataloader_idx)
        if padding is None:
            return [True] * count
        rank, num_replicas, dataset_len = padding
        return [rank + (first + offset) * num_replicas < dataset_len for offset in range(count)]

    @staticmethod
    def _sync_xla_metric_inputs(pl_module: Any) -> None:
        """Materialize lazy XLA tensors once before host transfers."""
        if getattr(getattr(pl_module, "device", None), "type", None) != "xla":
            return
        import torch_xla  # type: ignore[import-not-found]

        torch_xla.sync(wait=True)

    def _get_crowd_regions(self, trainer: Any, split: str) -> dict[int, list[CrowdRegion]]:
        """Resolve crowd regions for ``split`` on first use."""
        if split not in self._crowd_regions:
            coco_api = _split_coco_api(trainer, split)
            self._crowd_regions[split] = crowd_regions_from_coco(coco_api) if coco_api is not None else {}
        return self._crowd_regions[split]

    @staticmethod
    def _convert_preds(preds: Sequence[Mapping[str, Tensor]]) -> list[dict[str, Tensor]]:
        """Squeeze 4-D ``[K, 1, H, W]`` masks to ``[K, H, W]`` when present."""
        converted: list[dict[str, Tensor]] = []
        for pred in preds:
            entry = dict(pred)
            if "masks" in entry and entry["masks"].ndim == 4 and entry["masks"].shape[1] == 1:
                entry["masks"] = entry["masks"].squeeze(1)
            converted.append(entry)
        return converted

    @staticmethod
    def _convert_targets(
        targets: Sequence[Mapping[str, Tensor]],
        preds: Sequence[Mapping[str, Tensor]] | None,
        *,
        crowd_regions: Mapping[int, Sequence[CrowdRegion]],
        use_segm: bool,
        mask_geometry: Any = None,
    ) -> list[dict[str, Tensor]]:
        """Convert normalized CxCyWH targets to original-pixel xyxy boxes and append crowd rows."""
        converted: list[dict[str, Tensor]] = []
        for index, target in enumerate(targets):
            orig_size = target["orig_size"].detach().cpu().tolist()
            height, width = int(orig_size[0]), int(orig_size[1])
            scale = target["boxes"].new_tensor([width, height, width, height])
            boxes = box_cxcywh_to_xyxy(target["boxes"]) * scale
            labels = target["labels"]

            image_id_tensor = target.get("image_id")
            image_id = int(image_id_tensor.reshape(-1)[0].item()) if image_id_tensor is not None else None
            regions = crowd_regions.get(image_id, ()) if image_id is not None and crowd_regions else ()
            if regions:
                boxes = torch.cat([boxes, boxes.new_tensor([region.box for region in regions])])
                labels = torch.cat([labels, labels.new_tensor([region.label for region in regions])])

            entry: dict[str, Tensor] = {"boxes": boxes, "labels": labels}
            if use_segm and "masks" in target:
                mask_size = (height, width)
                if preds is not None and "masks" in preds[index]:
                    pred_mask_shape = preds[index]["masks"].shape
                    mask_size = (int(pred_mask_shape[-2]), int(pred_mask_shape[-1]))
                target_masks = target["masks"]
                rows = cols = None
                content_height = height
                content_width = width
                if mask_geometry is not None:
                    content_height, content_width = mask_geometry.content_sizes[index]
                    target_masks = target_masks[:, :content_height, :content_width]
                    if mask_geometry.native_grid is not None and preds is not None and "masks" in preds[index]:
                        canvas_height, canvas_width = mask_geometry.canvas_size
                        grid_height, grid_width = mask_geometry.native_grid
                        rows = torch.arange(mask_size[0], device="cpu") * canvas_height // grid_height
                        cols = torch.arange(mask_size[1], device="cpu") * canvas_width // grid_width
                        target_masks = target_masks.index_select(-2, rows.to(target_masks.device)).index_select(
                            -1, cols.to(target_masks.device)
                        )
                masks = resize_masks_nearest(target_masks.bool(), mask_size)
                if regions:
                    crowd_masks = convert_coco_poly_to_mask(
                        [region.segmentation for region in regions], height, width
                    )
                    if rows is not None and cols is not None:
                        crowd_masks = resize_masks_nearest(crowd_masks.bool(), (content_height, content_width))
                        crowd_masks = crowd_masks.index_select(-2, rows).index_select(-1, cols)
                    crowd_masks = resize_masks_nearest(crowd_masks.bool(), mask_size).to(masks.device)
                    masks = torch.cat([masks, crowd_masks])
                entry["masks"] = masks
            if regions:
                iscrowd = target["iscrowd"] if "iscrowd" in target else torch.zeros_like(target["labels"])
                entry["iscrowd"] = torch.cat([iscrowd, iscrowd.new_ones(len(regions))])
            elif "iscrowd" in target:
                entry["iscrowd"] = target["iscrowd"]
            converted.append(entry)
        return converted

    def _load_sample_image(
        self,
        *,
        image_id: int | None,
        raw_target: Mapping[str, Tensor],
        image_tensor: Tensor | None,
    ) -> Image.Image | None:
        """Load the original upright RGB image from disk, or fall back to denormalizing ``image_tensor``."""
        orig_size = raw_target["orig_size"].detach().cpu().tolist()
        orig_height, orig_width = int(orig_size[0]), int(orig_size[1])

        if image_id is not None and image_id in self._image_paths_by_id:
            disk_path = self._image_paths_by_id[image_id]
            if disk_path.is_file():
                try:
                    with Image.open(disk_path) as opened:
                        return upright_image(opened, exif_orientation(opened)).convert("RGB")
                except OSError as exc:
                    logger.warning("Could not read image %s for FP/FN visualization: %s", disk_path, exc)

        if image_tensor is None:
            return None
        resized_size = raw_target.get("size")
        if resized_size is not None:
            resized_vals = resized_size.detach().cpu().tolist()
            resized_height, resized_width = int(resized_vals[0]), int(resized_vals[1])
            cropped = image_tensor[:, :resized_height, :resized_width]
        else:
            cropped = image_tensor
        pil_image = Image.fromarray(denormalize_for_display(cropped))
        if pil_image.size != (orig_width, orig_height) and orig_width > 0 and orig_height > 0:
            pil_image = pil_image.resize((orig_width, orig_height), Image.Resampling.BILINEAR)
        return pil_image

    def _resolve_output_stem(self, image_id: int | None) -> str:
        """Return a unique filename stem for one sample within the current evaluation run."""
        if image_id is not None and image_id in self._output_stems_by_id:
            candidate = self._output_stems_by_id[image_id]
        elif image_id is not None:
            candidate = f"image_{image_id}"
        else:
            candidate = f"sample_{self._sample_counter}"
        self._sample_counter += 1

        if candidate not in self._used_stems:
            self._used_stems.add(candidate)
            return candidate
        rank = dist.get_rank() if is_dist_avail_and_initialized() else 0
        unique = f"{candidate}_r{rank}_{self._sample_counter}"
        self._used_stems.add(unique)
        return unique

    def _process_batch(
        self,
        trainer: Any,
        pl_module: Any,
        outputs: Tensor | Mapping[str, Any] | None,
        batch: Any,
        dataloader_idx: int,
        *,
        split: str,
    ) -> None:
        """Evaluate FP/FN per real sample in the batch and write side-by-side images for errors."""
        if not isinstance(outputs, Mapping) or "results" not in outputs or "targets" not in outputs:
            return
        raw_targets = outputs["targets"]
        raw_results = outputs["results"]
        mask_geometry = outputs.get("mask_geometry")
        keep = self._next_real_sample_mask(len(raw_targets), dataloader_idx)

        batch_tensors: Tensor | None = None
        if isinstance(batch, (tuple, list)) and len(batch) >= 1:
            samples = batch[0]
            if isinstance(samples, NestedTensor):
                batch_tensors = samples.tensors
            elif isinstance(samples, Tensor):
                batch_tensors = samples

        if not all(keep):
            filtered_results = [item for item, real in zip(raw_results, keep, strict=True) if real]
            filtered_targets = [item for item, real in zip(raw_targets, keep, strict=True) if real]
            if mask_geometry is not None:
                mask_geometry = mask_geometry._replace(
                    content_sizes=[
                        size for size, real in zip(mask_geometry.content_sizes, keep, strict=True) if real
                    ]
                )
            sample_tensors: list[Tensor | None] = (
                [batch_tensors[idx] for idx, real in enumerate(keep) if real]
                if batch_tensors is not None
                else [None] * len(filtered_targets)
            )
        else:
            filtered_results = list(raw_results)
            filtered_targets = list(raw_targets)
            sample_tensors = (
                [batch_tensors[idx] for idx in range(len(filtered_targets))]
                if batch_tensors is not None
                else [None] * len(filtered_targets)
            )

        if not filtered_targets:
            return

        self._sync_xla_metric_inputs(pl_module)
        preds = self._convert_preds(filtered_results)
        crowd_regions = self._get_crowd_regions(trainer, split)
        targets = self._convert_targets(
            filtered_targets,
            preds if self._use_segm_matching else None,
            crowd_regions=crowd_regions,
            use_segm=self._use_segm_matching,
            mask_geometry=mask_geometry,
        )

        for pred, target, raw_target, image_tensor in zip(
            preds, targets, filtered_targets, sample_tensors, strict=True
        ):
            result = match_image_fp_fn(
                pred,
                target,
                conf_threshold=self._conf_threshold,
                iou_threshold=self._iou_threshold,
                use_masks=self._use_segm_matching,
            )
            if not result.has_fp and not result.has_fn:
                continue

            image_id_tensor = raw_target.get("image_id")
            image_id = int(image_id_tensor.reshape(-1)[0].item()) if image_id_tensor is not None else None
            pil_image = self._load_sample_image(
                image_id=image_id,
                raw_target=raw_target,
                image_tensor=image_tensor,
            )
            if pil_image is None:
                continue

            stem = self._resolve_output_stem(image_id)
            if result.has_fp:
                save_fp_fn_comparison(
                    pil_image,
                    result,
                    self.fp_dir / f"{stem}.png",
                    mode="fp",
                    class_id_to_name=self._cat_id_to_name,
                    conf_threshold=self._conf_threshold,
                    iou_threshold=self._iou_threshold,
                    image_name=stem,
                )
                self.fp_count += 1
            if result.has_fn:
                save_fp_fn_comparison(
                    pil_image,
                    result,
                    self.fn_dir / f"{stem}.png",
                    mode="fn",
                    class_id_to_name=self._cat_id_to_name,
                    conf_threshold=self._conf_threshold,
                    iou_threshold=self._iou_threshold,
                    image_name=stem,
                )
                self.fn_count += 1

    def _finalize_epoch(self, trainer: Any, pl_module: Any, *, split: str) -> None:
        """Reduce per-rank FP/FN counts across DDP and log output directory summary."""
        total_fp = self.fp_count
        total_fn = self.fn_count
        if is_dist_avail_and_initialized():
            counts = torch.tensor([total_fp, total_fn], dtype=torch.int64, device=getattr(pl_module, "device", "cpu"))
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
            total_fp = int(counts[0].item())
            total_fn = int(counts[1].item())

        if not getattr(trainer, "is_global_zero", True):
            return

        self.fp_dir.mkdir(parents=True, exist_ok=True)
        self.fn_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "%s FP/FN visualizations saved under %s (FP images: %d -> %s, FN images: %d -> %s; conf>=%.2f, iou>=%.2f).",
            split.capitalize(),
            self.split_dir,
            total_fp,
            self.fp_dir,
            total_fn,
            self.fn_dir,
            self._conf_threshold,
            self._iou_threshold,
        )


__all__: list[str] = ["FPFNVisualizationCallback"]
