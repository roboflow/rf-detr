# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Extracted from lwdetr.py (Phase 10)
# Original copyrights: LW-DETR (Baidu), Conditional DETR (Microsoft),
# DETR (Facebook), Deformable DETR (SenseTime)
# ------------------------------------------------------------------------
"""Post-processing module for converting model outputs to COCO API format."""

from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from rfdetr.utilities import box_ops
from rfdetr.utilities.tensors import NestedTensor, _bilinear_grid_sample

# Number of masks upsampled per interpolation call. Bounds peak memory when many masks are
# resized to full image resolution (e.g. K=300 at 1080p would otherwise allocate gigabytes).
_MASK_CHUNK = 32

#: Masks per image that a CUDA prediction resizes before it knows how many pass the threshold. At a threshold of 0.5 a
#: COCO val2017 image keeps 4 on average.
_LEADING_MASKS = 8
#: Pixels those masks of one image may have together (128 MiB in float32), so that a large image with few detections
#: resizes fewer.
_LEADING_MASK_PIXELS = 2**25


class _EvalMaskGeometry(NamedTuple):
    """Keep content bounds and the optional native output grid tied to the input canvas."""

    canvas_size: tuple[int, int]
    content_sizes: list[tuple[int, int]]
    native_grid: tuple[int, int] | None


def _upsample_masks(masks: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize mask logits to an image's size, a chunk at a time, and threshold them at 0.

    Args:
        masks: Mask logits with shape ``(K, Hm, Wm)``.
        height: Image height.
        width: Image width.

    Returns:
        Boolean masks with shape ``(K, 1, height, width)``.

    Examples:
        >>> _upsample_masks(torch.tensor([[[1.0, -1.0]]]), 1, 4).tolist()
        [[[[True, True, False, False]]]]
    """
    if masks.shape[0] == 0:
        return masks.new_empty((0, 1, height, width), dtype=torch.bool)
    # The list-plus-cat path keeps every bool chunk live and then copies all of them again into the
    # concatenated result. Preallocation avoids that duplicate output allocation for CPU and larger
    # CUDA selections. For CUDA selections of at most four chunks, the old path's partial-output peak
    # is lower than the flat full-output allocation; keep it there to avoid the known low-K regression.
    # Backends without a verified `out=` implementation use the established path until CI covers it.
    use_preallocated = masks.device.type in {"cpu", "cuda"} and not (
        masks.device.type == "cuda" and masks.shape[0] <= 4 * _MASK_CHUNK
    )
    if not use_preallocated:
        chunks = [
            F.interpolate(
                masks[start : start + _MASK_CHUNK].unsqueeze(1),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            > 0.0
            for start in range(0, masks.shape[0], _MASK_CHUNK)
        ]
        return torch.cat(chunks, dim=0)
    resized = masks.new_empty((masks.shape[0], 1, height, width), dtype=torch.bool)
    for start in range(0, masks.shape[0], _MASK_CHUNK):
        interpolated = F.interpolate(
            masks[start : start + _MASK_CHUNK].unsqueeze(1),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        torch.gt(interpolated, 0.0, out=resized[start : start + _MASK_CHUNK])
        del interpolated
    return resized


class PostProcess(nn.Module):
    """Convert raw RF-DETR model outputs into per-image prediction tensors.

    The postprocessor is shared by detection, segmentation, and keypoint inference. It selects top scoring query/class
    pairs, scales boxes back to the requested image sizes, and then delegates to the head-specific private helper for
    masks, keypoints, or box-only results.
    """

    def __init__(
        self,
        num_select: int = 300,
        num_keypoints_per_class: list[int] | None = None,
        trace_alpha: float = 0.2,
        upsample_masks_to_image_size: bool = True,
    ) -> None:
        super().__init__()
        if num_select < 0:
            raise ValueError(f"num_select must be non-negative; got {num_select}")
        self.num_select = num_select
        self.num_keypoints_per_class = num_keypoints_per_class or []
        self.trace_alpha = trace_alpha
        self.upsample_masks_to_image_size = upsample_masks_to_image_size

    @torch.no_grad()
    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_sizes: torch.Tensor,
        score_threshold: float | None = None,
        *,
        mask_geometry: _EvalMaskGeometry | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Convert raw model tensors into per-image detection dictionaries.

        Args:
            outputs: Model output dictionary containing ``pred_logits`` and ``pred_boxes`` plus optional
                ``pred_masks`` or ``pred_keypoints``.
            target_sizes: Per-image ``(height, width)`` tensor. For inference and evaluation this should be the
                original image size so normalized boxes and keypoints are returned in source-image pixel coordinates.
            score_threshold: Optional confidence threshold already known to the caller. Detections scoring at or
                below it are dropped before masks are resized, so the upsample only runs on detections the caller
                keeps. The keypoint path ignores it: it rewrites scores after selection (uncertainty fusion), so
                filtering on the pre-fusion scores would not match the caller's own filter. The box-only path acts
                on it for CPU outputs, where it sorts only the scores above the threshold instead of every
                query/class pair; on an accelerator the full sort is cheap and every selected row is kept. ``None``
                (the default) keeps every selected detection, which is what evaluation relies on.
            mask_geometry: Content extents for segmentation evaluation of a spatially padded batch. Only masks use it.

        Returns:
            One dictionary per image. Every dictionary contains ``scores``, ``labels``, and ``boxes`` in absolute
            pixel coordinates clamped to the respective image dimensions, and ``query_indices``, the decoder query
            each row comes from (one query can give several rows, one per class). Segmentation outputs also contain
            ``masks``. Keypoint outputs also contain ``keypoints`` and ``keypoint_precision_cholesky``. With
            ``score_threshold`` set, segmentation dictionaries, and box-only dictionaries computed on the CPU, hold
            only the detections above it — fewer rows, never different ones. Those of a segmentation model on CUDA
            hold their masks on the device and every other tensor on the CPU, unless ``upsample_masks_to_image_size``
            is off: then every tensor is on the device.
        """
        out_logits, out_bbox = outputs["pred_logits"], outputs["pred_boxes"]
        out_masks = outputs.get("pred_masks")
        out_keypoints = outputs.get("pred_keypoints")
        self._validate_outputs(out_logits, out_masks, out_keypoints, target_sizes)

        if (
            score_threshold is not None
            and out_masks is None
            and out_keypoints is None
            and out_logits.device.type == "cpu"
        ):
            return self._postprocess_boxes_above_threshold(out_logits, out_bbox, target_sizes, score_threshold)

        scores, labels, topk_boxes = self._select_topk(out_logits)
        # The sizes may be on the host, which saves the mask path from waiting for the device to read them.
        device_sizes = target_sizes.to(out_bbox.device, non_blocking=out_bbox.is_cuda)
        boxes = self._gather_and_scale_boxes(out_bbox, topk_boxes, device_sizes)

        if out_masks is not None:
            if score_threshold is not None and out_masks.is_cuda and self.upsample_masks_to_image_size:
                return self._postprocess_cuda_masks_above_threshold(
                    out_masks, scores, labels, boxes, topk_boxes, target_sizes, score_threshold
                )
            return self._postprocess_masks(
                out_masks,
                scores,
                labels,
                boxes,
                topk_boxes,
                target_sizes,
                self.upsample_masks_to_image_size,
                score_threshold=score_threshold,
                mask_geometry=mask_geometry,
            )
        if out_keypoints is not None:
            return self._postprocess_keypoints(out_keypoints, scores, labels, boxes, topk_boxes, device_sizes)
        return self._postprocess_boxes(scores, labels, boxes, topk_boxes)

    @torch.no_grad()
    def select_queries(
        self, outputs: dict[str, torch.Tensor], target_sizes: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the top-scoring query/class pairs with the query each comes from, without decoding masks.

        The rows, their order and their values are those :meth:`forward` returns with no ``score_threshold`` for box
        and segmentation outputs, and the query indices equal its ``query_indices``. Keypoint scores differ: these are
        the plain sigmoid scores, which :meth:`forward` then fuses with the keypoint uncertainty. The query indices let
        a caller pick a row's mask logits itself, once it knows which rows it keeps, instead of resizing a mask for
        every row.

        Args:
            outputs: Model outputs holding ``pred_logits`` and ``pred_boxes``; other heads are ignored.
            target_sizes: Per-image ``(height, width)`` tensor with shape ``(B, 2)``.

        Returns:
            ``(B, K)`` scores, ``(B, K)`` class labels, ``(B, K, 4)`` absolute ``xyxy`` boxes clamped to the image, and
            ``(B, K)`` query indices, with ``K = min(num_select, Q * C)``.

        Examples:
            >>> outputs = {
            ...     "pred_logits": torch.tensor([[[0.0, 2.0], [1.0, -1.0]]]),
            ...     "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.2], [0.25, 0.25, 0.5, 0.5]]]),
            ... }
            >>> postprocess = PostProcess(num_select=2)
            >>> scores, labels, boxes, queries = postprocess.select_queries(outputs, torch.tensor([[10, 20]]))
            >>> labels.tolist(), queries.tolist(), boxes[0, 1].tolist()
            ([[1, 0]], [[0, 1]], [0.0, 0.0, 10.0, 5.0])
        """
        scores, labels, queries = self._select_topk(outputs["pred_logits"])
        boxes = self._gather_and_scale_boxes(outputs["pred_boxes"], queries, target_sizes)
        return scores, labels, boxes, queries

    @staticmethod
    def _validate_outputs(
        out_logits: torch.Tensor,
        out_masks: torch.Tensor | None,
        out_keypoints: torch.Tensor | None,
        target_sizes: torch.Tensor,
    ) -> None:
        """Validate mutually exclusive output heads and per-image target sizes.

        Args:
            out_logits: Classification logits with shape ``(B, Q, C)``.
            out_masks: Optional mask logits from segmentation models.
            out_keypoints: Optional keypoint predictions from keypoint models.
            target_sizes: Per-image ``(height, width)`` tensor with shape
                ``(B, 2)``.

        Raises:
            ValueError: If both masks and keypoints are present in the model
                outputs at the same time. Mask and keypoint heads are mutually
                exclusive at inference.
            AssertionError: If batch dimensions do not match ``target_sizes``.
        """
        if out_masks is not None and out_keypoints is not None:
            raise ValueError("masks and keypoints cannot be used together in postprocessing.")
        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

    def _select_topk(self, out_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select the highest scoring query/class pairs.

        Args:
            out_logits: Classification logits with shape ``(B, Q, C)``.

        Returns:
            Tuple containing selected scores, class labels, and query indices.
            Scores are sigmoid probabilities before any keypoint uncertainty
            fusion. Labels are class indices and query indices select rows from
            box/mask/keypoint outputs.
        """
        prob = out_logits.sigmoid()
        logits_for_topk = prob.view(out_logits.shape[0], -1)
        num_to_select = min(self.num_select, logits_for_topk.shape[1])
        # Use the same deterministic tie rule as the torch-free export decoders: descending
        # score, then ascending flattened query/class index.
        sorted_indexes = torch.argsort(logits_for_topk, dim=1, descending=True, stable=True)
        topk_indexes = sorted_indexes[:, :num_to_select]
        topk_values = logits_for_topk.gather(1, topk_indexes)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        return scores, labels, topk_boxes

    def _postprocess_boxes_above_threshold(
        self,
        out_logits: torch.Tensor,
        out_bbox: torch.Tensor,
        target_sizes: torch.Tensor,
        score_threshold: float,
    ) -> list[dict[str, torch.Tensor]]:
        """Build box-only results holding the top-k rows that score above ``score_threshold``.

        The rows, their order and their values equal :meth:`_select_topk` followed by ``scores > score_threshold``.
        That full path sorts every query/class pair (27,300 for 300 queries and 91 classes), which dominates
        post-processing on the CPU, while a typical image keeps a few dozen rows.

        Args:
            out_logits: Classification logits with shape ``(B, Q, C)``.
            out_bbox: Normalized ``cxcywh`` boxes with shape ``(B, Q, 4)``.
            target_sizes: Per-image ``(height, width)`` tensor with shape ``(B, 2)``.
            score_threshold: Rows scoring at or below it are dropped.

        Returns:
            One result dict per image containing scores, labels, boxes and query indices, with a per-image row count.
        """
        prob = out_logits.sigmoid().view(out_logits.shape[0], -1)
        num_classes = out_logits.shape[2]
        num_to_select = min(self.num_select, prob.shape[1])
        results = []
        for i in range(prob.shape[0]):
            prob_i = prob[i]
            candidates = (prob_i > score_threshold).nonzero(as_tuple=True)[0]
            if candidates.numel() > num_to_select:
                # More rows pass than the top-k keeps, so the full sort decides which survive; all of them pass.
                order = torch.argsort(prob_i, descending=True, stable=True)[:num_to_select]
            else:
                # Every candidate outscores every other row, and `nonzero` lists them by ascending index, so a stable
                # sort of the candidates alone gives the full sort's order: descending score, then ascending index.
                order = candidates[torch.argsort(prob_i[candidates], descending=True, stable=True)]
            query = (order // num_classes).unsqueeze(0)
            boxes = self._gather_and_scale_boxes(out_bbox[i : i + 1], query, target_sizes[i : i + 1])[0]
            results.append(
                {"scores": prob_i[order], "labels": order % num_classes, "boxes": boxes, "query_indices": query[0]}
            )
        return results

    @staticmethod
    def _gather_and_scale_boxes(
        out_bbox: torch.Tensor,
        topk_boxes: torch.Tensor,
        target_sizes: torch.Tensor,
    ) -> torch.Tensor:
        """Gather selected boxes and scale normalized coordinates to pixels.

        Args:
            out_bbox: Normalized ``cxcywh`` boxes with shape ``(B, Q, 4)``.
            topk_boxes: Query indices selected by :meth:`_select_topk`.
            target_sizes: Per-image ``(height, width)`` tensor.

        Returns:
            Absolute ``xyxy`` boxes with shape ``(B, K, 4)`` in pixel units,
            clamped to ``[0, width]`` for x-coordinates and ``[0, height]`` for y-coordinates.
            Float16 and bfloat16 boxes are decoded and returned in float32.
        """
        boxes = torch.gather(out_bbox, 1, topk_boxes.unsqueeze(-1).expand(-1, -1, 4))
        # Widen before computing corners to avoid rounding them in the model's half-precision dtype.
        if boxes.dtype in (torch.float16, torch.bfloat16):
            boxes = boxes.float()
        boxes = box_ops.box_cxcywh_to_xyxy(boxes)
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1).to(boxes.dtype)
        boxes = boxes * scale_fct[:, None, :]
        # Model regression is unbounded; clamp to valid pixel range before returning.
        boxes = boxes.clamp_min(0.0).clamp(max=scale_fct[:, None, :])
        return boxes

    @staticmethod
    def _postprocess_masks(
        out_masks: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        boxes: torch.Tensor,
        topk_boxes: torch.Tensor,
        target_sizes: torch.Tensor,
        upsample_masks_to_image_size: bool = True,
        *,
        score_threshold: float | None = None,
        mask_geometry: _EvalMaskGeometry | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Attach segmentation masks for selected detections.

        Args:
            out_masks: Raw mask logits with shape ``(B, Q, Hm, Wm)``.
            scores: Selected object scores with shape ``(B, K)``.
            labels: Selected class labels with shape ``(B, K)``.
            boxes: Selected absolute boxes with shape ``(B, K, 4)``.
            topk_boxes: Selected query indices with shape ``(B, K)``.
            target_sizes: Per-image ``(height, width)`` tensor used for mask resizing when
                ``upsample_masks_to_image_size`` is ``True``.
            upsample_masks_to_image_size: When ``True`` (default), resize masks to the target
                image size — the standard behaviour required for correct-resolution inference
                output. When ``False``, skip the resize and return masks thresholded at the
                model's native ``(Hm, Wm)`` mask-head resolution instead — cheaper (no
                interpolation, no chunking needed) but masks are then at a different resolution
                than boxes/ground truth; callers comparing them against full-resolution masks
                (e.g. COCO segm mAP) must downsize the other side to match, or the comparison is
                meaningless. Intended for opt-in, validation-only cost reduction (see
                ``TrainConfig.eval_masks_head_resolution``), not for inference output.
            score_threshold: Optional confidence threshold already known to the caller. Detections scoring at or
                below it are dropped before the gather, so no mask the caller discards is ever gathered, resized or
                thresholded. Applies to both ``upsample_masks_to_image_size`` branches. ``None`` (the default) keeps
                every selected detection.
            mask_geometry: Content extents for segmentation evaluation of a spatially padded batch.

        Returns:
            One result dict per image containing scores, labels, boxes, query indices, and boolean masks —
            resized to the target image size, or left at native mask-head resolution per
            ``upsample_masks_to_image_size``.
        """
        results = []
        # Read every resize target in one device-to-host synchronization. Calling
        # target_sizes[i].tolist() inside the loop forces a separate CUDA sync per image.
        target_sizes_list = target_sizes.tolist() if upsample_masks_to_image_size and out_masks.shape[0] else []
        for i in range(out_masks.shape[0]):
            scores_i, labels_i, boxes_i, k_idx = scores[i], labels[i], boxes[i], topk_boxes[i]
            if score_threshold is not None:
                # A boolean-mask index (t[mask]) runs `nonzero` internally and forces a device sync
                # on each use; materialise the kept indices once so the four selections share a single
                # sync instead of four. Integer indexing preserves row order, so the result is identical.
                sel = (scores_i > score_threshold).nonzero(as_tuple=True)[0]
                scores_i, labels_i = scores_i[sel], labels_i[sel]
                boxes_i, k_idx = boxes_i[sel], k_idx[sel]
            res_i = {"scores": scores_i, "labels": labels_i, "boxes": boxes_i, "query_indices": k_idx}
            # `index_select` picks whole mask planes without materialising the [K, Hm, Wm] int64
            # index tensor a `gather` needs (84 MiB at K=300, 192x192 masks).
            head_masks = out_masks[i]
            content_scale = None
            if mask_geometry is not None:
                canvas_height, canvas_width = mask_geometry.canvas_size
                content_height, content_width = mask_geometry.content_sizes[i]
                head_height, head_width = head_masks.shape[-2:]
                if mask_geometry.native_grid not in (None, (head_height, head_width)):
                    # Callers sample their targets on the recorded grid, so masks on another one would not line up.
                    raise ValueError(
                        f"A forward pre-hook changed the mask grid from {mask_geometry.native_grid} to "
                        f"{(head_height, head_width)}, which a padded batch with masks at head resolution does not "
                        "support."
                    )
                extent_y = content_height * head_height
                extent_x = content_width * head_width
                # Keep cells centered inside content, or the first overlapping cell at very coarse resolution.
                rows = max(1, (extent_y + (canvas_height - 1) // 2) // canvas_height)
                cols = max(1, (extent_x + (canvas_width - 1) // 2) // canvas_width)
                head_masks = head_masks[:, :rows, :cols]
                if extent_y != rows * canvas_height or extent_x != cols * canvas_width:
                    content_scale = (extent_y / (rows * canvas_height), extent_x / (cols * canvas_width))
            masks_i = head_masks.index_select(0, k_idx)  # [K, Hm, Wm]
            if not upsample_masks_to_image_size:
                res_i["masks"] = (masks_i > 0.0).unsqueeze(1)  # [K,1,Hm,Wm] bool, native resolution
                results.append(res_i)
                continue
            h, w = target_sizes_list[i]
            if content_scale is not None and masks_i.shape[0]:
                # Use exact image extents before thresholding, and clamp to retained cells so padding cannot bleed in.
                grid_dtype = torch.float64 if masks_i.dtype == torch.float64 else torch.float32
                grid_y = (torch.arange(h, device=masks_i.device, dtype=grid_dtype) + 0.5) * (
                    2 * content_scale[0] / h
                ) - 1
                grid_x = (torch.arange(w, device=masks_i.device, dtype=grid_dtype) + 0.5) * (
                    2 * content_scale[1] / w
                ) - 1
                pixel_y, pixel_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
                grid = torch.stack((pixel_x, pixel_y), dim=-1).unsqueeze(0)
                masks_resized = masks_i.new_empty((masks_i.shape[0], 1, int(h), int(w)), dtype=torch.bool)
                for start in range(0, masks_i.shape[0], _MASK_CHUNK):
                    chunk = masks_i[start : start + _MASK_CHUNK].to(grid_dtype).unsqueeze(0)
                    sampled = _bilinear_grid_sample(chunk, grid, padding_mode="border")
                    masks_resized[start : start + _MASK_CHUNK, 0] = sampled[0] > 0
                masks_i = masks_resized
            else:
                masks_i = _upsample_masks(masks_i, int(h), int(w))
            res_i["masks"] = masks_i
            results.append(res_i)
        return results

    @staticmethod
    def _postprocess_cuda_masks_above_threshold(
        out_masks: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        boxes: torch.Tensor,
        topk_boxes: torch.Tensor,
        target_sizes: torch.Tensor,
        score_threshold: float,
    ) -> list[dict[str, torch.Tensor]]:
        """Return what :meth:`_postprocess_masks` returns with a threshold, with one wait for the device per batch.

        The host has to wait to learn which rows pass the threshold. The rows are sorted by score, so the masks it will
        most likely keep are resized before that wait, and the wait itself is the copy of all rows, which leaves the
        caller nothing more to wait for but the masks.

        Args:
            out_masks: Raw mask logits with shape ``(B, Q, Hm, Wm)``.
            scores: Selected object scores with shape ``(B, K)``, in descending order.
            labels: Selected class labels with shape ``(B, K)``.
            boxes: Selected absolute boxes with shape ``(B, K, 4)``.
            topk_boxes: Selected query indices with shape ``(B, K)``.
            target_sizes: Per-image ``(height, width)`` tensor. On another device than the CPU, reading it is a second
                wait.
            score_threshold: Rows scoring at or below it are dropped.

        Returns:
            One result dict per image. The masks are on the device, every other tensor is on the CPU.
        """
        sizes = target_sizes.tolist()
        leading_masks = []
        for masks_i, k_idx, (h, w) in zip(out_masks, topk_boxes, sizes):
            num_leading = min(_LEADING_MASKS, _LEADING_MASK_PIXELS // max(1, int(h) * int(w)))
            leading_masks.append(_upsample_masks(masks_i.index_select(0, k_idx[:num_leading]), int(h), int(w)))
        # Wide enough for the scores and boxes to come back exactly; class ids and query indices stay below 2**24.
        dtype = torch.promote_types(torch.promote_types(torch.float32, scores.dtype), boxes.dtype)
        rows = torch.cat(
            [boxes.to(dtype), torch.stack([scores.to(dtype), labels.to(dtype), topk_boxes.to(dtype)], dim=-1)], dim=-1
        ).cpu()
        results = []
        for i, rows_i in enumerate(rows):
            scores_i = rows_i[:, 4].to(scores.dtype)
            kept = (scores_i > score_threshold).nonzero(as_tuple=True)[0]
            rows_i, k_idx = rows_i[kept], rows_i[kept, 6].to(topk_boxes.dtype)
            num_kept = len(kept)
            # A NaN score sorts first and passes no threshold, so the kept rows need not be the leading ones.
            if num_kept <= len(leading_masks[i]) and torch.equal(kept, torch.arange(num_kept, device=kept.device)):
                masks_i = leading_masks[i][:num_kept]
            else:
                h, w = sizes[i]
                device_idx = k_idx.to(out_masks.device, non_blocking=out_masks.is_cuda)
                masks_i = _upsample_masks(out_masks[i].index_select(0, device_idx), int(h), int(w))
            results.append(
                {
                    "scores": scores_i[kept],
                    "labels": rows_i[:, 5].to(labels.dtype),
                    "boxes": rows_i[:, :4].to(boxes.dtype),
                    "query_indices": k_idx,
                    "masks": masks_i,
                }
            )
        return results

    def _postprocess_keypoints(
        self,
        out_keypoints: torch.Tensor,
        scores: torch.Tensor,
        labels: torch.Tensor,
        boxes: torch.Tensor,
        topk_boxes: torch.Tensor,
        target_sizes: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Select class-specific keypoints and optionally fuse object scores.

        Args:
            out_keypoints: Raw keypoint predictions with shape
                ``(B, Q, C * max(K_c), D)`` where keypoint slots are padded per
                class.
            scores: Selected object scores before uncertainty fusion.
            labels: Selected class labels.
            boxes: Selected absolute boxes.
            topk_boxes: Selected query indices.
            target_sizes: Per-image ``(height, width)`` tensor.

        Returns:
            One result dict per image containing postprocessed object scores,
            labels, boxes, query indices, pixel-space keypoints, and raw precision-Cholesky
            parameters. When ``trace_alpha > 0``, scores for valid keypoint
            classes are fused with uncertainty from the active keypoints of the
            predicted class and normalized to ``[0, 1)``.
        """
        results = []
        max_num_keypoints = max(self.num_keypoints_per_class, default=0)
        num_keypoint_classes = len(self.num_keypoints_per_class)
        for i in range(out_keypoints.shape[0]):
            labels_i = labels[i]
            boxes_i = boxes[i]
            scores_i = scores[i]
            keypoints_i = self._gather_keypoints_for_queries(out_keypoints[i], topk_boxes[i])
            output_keypoints, output_keypoint_precision = self._empty_keypoint_outputs(
                keypoints_i,
                max_num_keypoints,
            )
            if num_keypoint_classes > 0 and max_num_keypoints > 0:
                scores_i, output_keypoints, output_keypoint_precision = self._decode_keypoints_for_image(
                    keypoints_i=keypoints_i,
                    labels_i=labels_i,
                    scores_i=scores_i,
                    target_size=target_sizes[i],
                    output_keypoints=output_keypoints,
                    output_keypoint_precision=output_keypoint_precision,
                    num_keypoint_classes=num_keypoint_classes,
                    max_num_keypoints=max_num_keypoints,
                )

            results.append(
                {
                    "scores": scores_i,
                    "labels": labels_i,
                    "boxes": boxes_i,
                    "query_indices": topk_boxes[i],
                    "keypoints": output_keypoints,
                    "keypoint_precision_cholesky": output_keypoint_precision,
                }
            )
        return results

    @staticmethod
    def _gather_keypoints_for_queries(out_keypoints_i: torch.Tensor, query_indices: torch.Tensor) -> torch.Tensor:
        """Gather keypoint predictions for the selected query rows of one image.

        Args:
            out_keypoints_i: Keypoint predictions for one image with shape
                ``(Q, C * max(K_c), D)``.
            query_indices: Top-k query indices for that image.

        Returns:
            Keypoint predictions aligned with the selected detections.
        """
        # `index_select` picks whole query rows without materialising the [K, C*max(K_c), D]
        # int64 index tensor a `gather` needs.
        return out_keypoints_i.index_select(0, query_indices)

    @staticmethod
    def _empty_keypoint_outputs(
        keypoints_i: torch.Tensor,
        max_num_keypoints: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Create zero/NaN-filled keypoint output tensors for one image.

        Args:
            keypoints_i: Gathered selected keypoint predictions for one image.
            max_num_keypoints: Maximum active keypoint count across classes.

        Returns:
            Tuple of pixel-space keypoint output ``(x, y, confidence)`` and raw
            precision-Cholesky output ``(log_l11, l21, log_l22)``. Inactive
            class-padded keypoints remain zeros for coordinates/confidence and
            NaN for precision.
        """
        output_keypoints = keypoints_i.new_zeros((keypoints_i.shape[0], max_num_keypoints, 3))
        output_keypoint_precision = keypoints_i.new_full((keypoints_i.shape[0], max_num_keypoints, 3), float("nan"))
        return output_keypoints, output_keypoint_precision

    def _decode_keypoints_for_image(
        self,
        *,
        keypoints_i: torch.Tensor,
        labels_i: torch.Tensor,
        scores_i: torch.Tensor,
        target_size: torch.Tensor,
        output_keypoints: torch.Tensor,
        output_keypoint_precision: torch.Tensor,
        num_keypoint_classes: int,
        max_num_keypoints: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode selected keypoints for one image into output tensors.

        Args:
            keypoints_i: Gathered selected keypoint predictions for one image.
            labels_i: Predicted class labels for selected detections.
            scores_i: Object scores before optional keypoint uncertainty fusion.
            target_size: Image ``(height, width)`` tensor.
            output_keypoints: Preallocated keypoint output tensor to fill.
            output_keypoint_precision: Preallocated precision output tensor to
                fill.
            num_keypoint_classes: Number of class slots in the keypoint schema.
            max_num_keypoints: Padded keypoint count per class slot.

        Returns:
            Updated object scores, keypoint outputs, and precision outputs. The
            input scores are returned as they are unless uncertainty fusion is applied.

        Raises:
            ValueError: If the padded keypoint dimension of ``keypoints_i`` is
                not equal to ``num_keypoint_classes * max_num_keypoints``.
        """
        total_padded_keypoint_slots = keypoints_i.shape[1]
        if total_padded_keypoint_slots != num_keypoint_classes * max_num_keypoints:
            raise ValueError(
                f"keypoints_i padded slot dimension ({total_padded_keypoint_slots}) must equal "
                f"num_keypoint_classes ({num_keypoint_classes}) * max_num_keypoints ({max_num_keypoints})."
            )
        # Each class is decoded for every row, and `torch.where` keeps the rows of that class. Selecting a class's rows
        # with a boolean mask instead would make the host wait for the device once per selection, because the size of
        # the result depends on the labels, while decoding a few hundred spare rows costs an accelerator nothing.
        keypoints_by_class = keypoints_i.view(
            keypoints_i.shape[0], num_keypoint_classes, max_num_keypoints, keypoints_i.shape[-1]
        )
        img_h, img_w = target_size
        has_precision = keypoints_i.shape[-1] >= 7
        fuses_trace = self.trace_alpha > 0 and has_precision
        # A class without keypoints keeps a log trace of 0.
        log_mean_traces = keypoints_i.new_zeros(keypoints_i.shape[0])
        for class_idx, num_active_keypoints in enumerate(self.num_keypoints_per_class):
            if num_active_keypoints <= 0:
                continue
            is_class = labels_i == class_idx
            active_keypoints = keypoints_by_class[:, class_idx, :num_active_keypoints]
            decoded = torch.stack(
                [
                    active_keypoints[..., 0] * img_w,
                    active_keypoints[..., 1] * img_h,
                    active_keypoints[..., 2].sigmoid(),
                ],
                dim=-1,
            )
            active_slots = output_keypoints[:, :num_active_keypoints]
            active_slots.copy_(torch.where(is_class[:, None, None], decoded, active_slots))
            if has_precision:
                active_slots = output_keypoint_precision[:, :num_active_keypoints]
                active_slots.copy_(torch.where(is_class[:, None, None], active_keypoints[..., 4:7], active_slots))
            if fuses_trace:
                # The helper promotes half inputs, and `torch.where` would promote its result with them.
                class_traces = self._keypoint_log_mean_trace(active_keypoints).to(log_mean_traces.dtype)
                log_mean_traces = torch.where(is_class, class_traces, log_mean_traces)

        if fuses_trace:
            fused_scores = self._fuse_scores_with_trace(scores_i, log_mean_traces)
            scores_i = torch.where(labels_i < num_keypoint_classes, fused_scores, scores_i)
        return scores_i, output_keypoints, output_keypoint_precision

    def _fuse_scores_with_trace(self, scores_i: torch.Tensor, log_mean_traces: torch.Tensor) -> torch.Tensor:
        """Fuse object scores with keypoint localization uncertainty.

        Args:
            scores_i: Object scores for one image before keypoint uncertainty fusion.
            log_mean_traces: Log of each detection's findability-weighted mean expected squared localization error, as
                implied by the predicted precision-Cholesky parameters.

        Returns:
            The scores multiplied by ``exp(-trace_alpha * log_mean_trace)`` and then normalized to ``[0, 1)``.
        """
        log_fused_scores = torch.log(scores_i) - self.trace_alpha * log_mean_traces
        normalized_scores = torch.sigmoid(log_fused_scores)
        # Keep the public contract strictly below 1.0 even when the log-fused score saturates.
        max_score = torch.nextafter(
            torch.ones_like(normalized_scores),
            torch.zeros_like(normalized_scores),
        )
        return torch.minimum(normalized_scores, max_score).to(scores_i.dtype)

    @staticmethod
    def _keypoint_log_mean_trace(active_keypoints: torch.Tensor) -> torch.Tensor:
        """Compute log mean covariance trace for active keypoints.

        Args:
            active_keypoints: Active keypoint predictions with shape
                ``(..., K, D)`` where ``K`` is the active keypoint count for the
                detection's class and ``D`` is the per-keypoint feature dim.
                Columns ``4:7`` are ``(log_l11, l21, log_l22)`` precision
                Cholesky parameters and column ``2`` is the findable logit. A
                leading batch dimension is supported so this can be called once
                for an entire class group of detections.

        Returns:
            Tensor with the leading batch dimensions of ``active_keypoints``
            (scalar when called on a single detection). Each entry is the log of
            the findability-weighted arithmetic mean trace of the covariance
            matrix. The computation stays in log space for numerical stability
            with very sharp or very uncertain predictions. Half-precision inputs
            use float32 to preserve the clamp floor and reduction precision.
        """
        if active_keypoints.dtype in (torch.float16, torch.bfloat16):
            active_keypoints = active_keypoints.float()
        log_l11 = active_keypoints[..., 4]
        l21 = active_keypoints[..., 5]
        log_l22 = active_keypoints[..., 6]
        w_find = active_keypoints[..., 2].sigmoid()
        log_t1 = -2.0 * log_l11
        log_t2 = -2.0 * log_l22
        log_t3 = 2.0 * torch.log(l21.abs().clamp(min=1e-12)) + log_t1 + log_t2
        log_trace_sigma = torch.logsumexp(torch.stack([log_t1, log_t2, log_t3], dim=-1), dim=-1)
        log_w_find = torch.log(w_find.clamp(min=1e-12))
        return torch.logsumexp(log_trace_sigma + log_w_find, dim=-1) - torch.logsumexp(log_w_find, dim=-1)

    @staticmethod
    def _postprocess_boxes(
        scores: torch.Tensor,
        labels: torch.Tensor,
        boxes: torch.Tensor,
        query_indices: torch.Tensor,
    ) -> list[dict[str, torch.Tensor]]:
        """Build detection-only result dictionaries.

        Args:
            scores: Selected object scores with shape ``(B, K)``.
            labels: Selected class labels with shape ``(B, K)``.
            boxes: Selected absolute boxes with shape ``(B, K, 4)``.
            query_indices: Selected query indices with shape ``(B, K)``.

        Returns:
            One result dict per image containing scores, labels, boxes, and query indices.
        """
        return [
            {"scores": score, "labels": label, "boxes": box, "query_indices": query}
            for score, label, box, query in zip(scores, labels, boxes, query_indices)
        ]


def _postprocess_eval_batch(
    postprocess: Callable[[dict[str, torch.Tensor], torch.Tensor], list[dict[str, torch.Tensor]]],
    outputs: dict[str, torch.Tensor],
    orig_sizes: torch.Tensor,
    samples: NestedTensor | torch.Tensor,
) -> tuple[list[dict[str, torch.Tensor]], _EvalMaskGeometry | None]:
    """Postprocess evaluation predictions in the unpadded image frame and return target crop sizes.

    On padded segmentation batches, the head's mask grid spans the full canvas. Crop to the grid cells whose centers
    fall inside each image before thresholding or upsampling. Boxes keep their original-size scaling.

    Every postprocessor is called through ``__call__``, so its validation and forward hooks run for each batch. Only an
    exact :class:`PostProcess` gets the crop: a subclass or a custom callable is called without it, because its own
    ``forward`` need not accept ``mask_geometry``.
    """
    masks = outputs.get("pred_masks")
    if (
        masks is None
        or type(postprocess) is not PostProcess
        or not isinstance(samples, NestedTensor)
        or samples.mask is None
        or samples.no_padding
    ):
        return postprocess(outputs, orig_sizes), None

    padding = samples.mask
    canvas_height, canvas_width = padding.shape[-2:]
    # The collator puts rectangular content in the top-left corner. Read both extents in one host transfer.
    sizes = [
        (height, width)
        for height, width in torch.stack(((~padding[:, :, 0]).sum(1), (~padding[:, 0, :]).sum(1)), dim=1).tolist()
    ]
    if all(size == (canvas_height, canvas_width) for size in sizes):
        return postprocess(outputs, orig_sizes), None

    mask_height, mask_width = masks.shape[-2:]
    native_grid = None if postprocess.upsample_masks_to_image_size else (mask_height, mask_width)
    geometry = _EvalMaskGeometry((canvas_height, canvas_width), sizes, native_grid)
    return postprocess(outputs, orig_sizes, mask_geometry=geometry), geometry
