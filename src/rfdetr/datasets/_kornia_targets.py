# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Targets of the Kornia augmentation pipeline: collating, unpacking and flip handling of boxes, masks and keypoints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from rfdetr.datasets._aug_utils import (
    IMAGENET_MEAN as IMAGENET_MEAN,
)
from rfdetr.datasets._aug_utils import (
    IMAGENET_STD as IMAGENET_STD,
)
from rfdetr.datasets._aug_utils import (
    keypoint_flip_permutation,
)
from rfdetr.datasets._torchvision import _filter_per_instance_fields

if TYPE_CHECKING:
    # Annotation only: the module imports Kornia, an optional dependency, at import time.
    pass

__doctest_requires__ = {"keypoint_horizontal_flip_mask": ["kornia"]}


#: Threshold applied to float32 mask values produced by Kornia augmentation.
#: Kornia forces nearest-neighbour resampling for the ``"mask"`` data key, so
#: output values are already in {0.0, 1.0}; the threshold is a defensive cast.
#: Must be updated if the pipeline is ever switched to bilinear interpolation.
_MASK_BINARIZE_THRESHOLD: float = 0.5


# ---------------------------------------------------------------------------
# Bounding-box utilities
# ---------------------------------------------------------------------------


def collate_boxes(
    targets: list[dict[str, Any]],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Pack variable-length xyxy boxes into a padded tensor and valid mask.

    Kornia ``AugmentationSequential`` expects boxes as ``[B, N_max, 4]``. This function zero-pads each image's boxes to
    the maximum count in the batch and returns a boolean mask indicating which entries are real.

    Args:
        targets: List of target dicts (one per image), each containing a
            ``"boxes"`` key with an ``[N_i, 4]`` tensor in xyxy format.
        device: Device on which to allocate the output tensors.

    Returns:
        Tuple of:
            - ``boxes_padded`` — ``[B, N_max, 4]`` float tensor (zero-padded).
            - ``valid_mask``   — ``[B, N_max]`` bool tensor (``True`` = real box).

        When ``B == 0`` or all images have zero boxes, both tensors have ``N_max == 0``.
    """
    if len(targets) == 0:
        return (
            torch.zeros(0, 0, 4, device=device),
            torch.zeros(0, 0, dtype=torch.bool, device=device),
        )

    box_counts = [t["boxes"].shape[0] for t in targets]
    n_max = max(box_counts) if box_counts else 0
    batch_size = len(targets)

    if n_max == 0:
        return (
            torch.zeros(batch_size, 0, 4, device=device),
            torch.zeros(batch_size, 0, dtype=torch.bool, device=device),
        )

    boxes_padded = torch.zeros(batch_size, n_max, 4, device=device)
    valid_mask = torch.zeros(batch_size, n_max, dtype=torch.bool, device=device)

    for i, t in enumerate(targets):
        n = t["boxes"].shape[0]
        if n > 0:
            boxes_padded[i, :n] = t["boxes"]
            valid_mask[i, :n] = True

    return boxes_padded, valid_mask


def collate_masks(
    targets: list[dict[str, Any]],
    device: torch.device,
    n_max: int,
    image_height: int,
    image_width: int,
) -> Tensor:
    """Pack variable-length instance masks into a zero-padded ``[B, N_max, H, W]`` tensor.

    Kornia ``AugmentationSequential`` expects masks as ``[B, N_max, H, W]`` when ``data_keys`` includes ``"mask"``.
    This function zero-pads each image's masks to *n_max* channels (matching the padding used by :func:`collate_boxes`)
    and converts boolean masks to ``float32`` for Kornia compatibility.

    Args:
        targets: List of target dicts (one per image).  Each dict may optionally
            contain a ``"masks"`` key with an ``[N_i, H, W]`` boolean tensor. Dicts without the key are treated as
            having zero instances.
        device: Device on which to allocate the output tensor.
        n_max: Maximum instance count across the batch — must equal
            ``collate_boxes(targets, device)[1].shape[1]`` to keep box/mask indices in sync.
        image_height: Spatial height ``H`` of each mask (pixels).
        image_width: Spatial width ``W`` of each mask (pixels).

    Returns:
        Float32 tensor of shape ``[B, N_max, H, W]``, zero-padded where ``N_i < N_max``.  Boolean input masks are cast
        to ``float32`` (``True → 1.0``, ``False → 0.0``).

    Examples:
        >>> import torch
        >>> targets = [{"masks": torch.ones(2, 8, 8, dtype=torch.bool)}]
        >>> out = collate_masks(targets, torch.device("cpu"), n_max=2, image_height=8, image_width=8)
        >>> out.shape
        torch.Size([1, 2, 8, 8])
        >>> out.dtype
        torch.float32
    """
    batch_size = len(targets)
    masks_padded = torch.zeros(batch_size, n_max, image_height, image_width, dtype=torch.float32, device=device)
    for i, t in enumerate(targets):
        if "masks" not in t or n_max == 0:
            continue
        masks_i = t["masks"].to(dtype=torch.float32, device=device)  # [N_i, H, W]
        n = min(masks_i.shape[0], n_max)
        if n > 0:
            masks_padded[i, :n] = masks_i[:n]
    return masks_padded


def collate_keypoints(targets: list[dict[str, Any]], device: torch.device, n_max: int) -> tuple[Tensor, Tensor]:
    """Pad keypoints to the box count and retain visibility separately.

    Kornia transforms only xy coordinates, so visibility travels outside the pipeline. Coordinates are copied
    unchanged, in the same frame as the input keypoints; this function performs no frame shift. Kornia's pixel-index
    convention flips ``x`` to ``width - 1 - x`` while RF-DETR's continuous coordinates flip to ``width - x``, so a
    caller that needs the latter shifts points (and boxes) by ``-0.5`` before the pipeline and ``+0.5`` after it, as
    ``RFDETRDataModule.on_after_batch_transfer`` does.

    Args:
        targets: Per-image targets with ``[N, K, 3]`` keypoints.
        device: Device holding the batch.
        n_max: Padded box count from :func:`collate_boxes`.

    Returns:
        Kornia xy points ``[B, n_max * K, 2]`` in the input coordinate frame and visibility
        ``[B, n_max, K]``. Both are float32; rows past an image's own instance count stay zero, and
        :func:`unpack_boxes` later zeroes joints that end up outside the image or invisible.

    Raises:
        ValueError: If a target's keypoints are not shaped ``[N, K, 3]`` with ``N <= n_max`` and the joint count
            ``K`` of the first target.

    Examples:
        >>> points, visibility = collate_keypoints(
        ...     [{"keypoints": torch.tensor([[[3., 4., 2.]]])}], torch.device("cpu"), 1
        ... )
        >>> points.tolist(), visibility.tolist()
        ([[[3.0, 4.0]]], [[[2.0]]])
    """
    if not targets:
        return torch.zeros(0, 0, 2, device=device), torch.zeros(0, 0, 0, device=device)
    k = targets[0]["keypoints"].shape[1]
    points = torch.zeros(len(targets), n_max, k, 2, dtype=torch.float32, device=device)
    visibility = torch.zeros(len(targets), n_max, k, dtype=torch.float32, device=device)
    for i, target in enumerate(targets):
        keypoints = target["keypoints"]
        if keypoints.ndim != 3 or keypoints.shape[1:] != (k, 3) or keypoints.shape[0] > n_max:
            raise ValueError(f"Expected keypoints with shape (N <= {n_max}, {k}, 3), got {tuple(keypoints.shape)}")
        n = keypoints.shape[0]
        points[i, :n] = keypoints[..., :2].to(device=device, dtype=torch.float32)
        visibility[i, :n] = keypoints[..., 2].to(device=device, dtype=torch.float32)
    return points.reshape(len(targets), n_max * k, 2), visibility


def keypoint_horizontal_flip_mask(pipeline: Any, batch_size: int, device: torch.device) -> Tensor:
    """Read per-image horizontal-flip draws from the completed Kornia pipeline.

    Kornia exposes sampled parameters through ``_params`` after a forward pass;
    the transform matrix alone cannot distinguish horizontal from vertical
    reflection. This mirrors the CPU-backend convention: only horizontal flips relabel left/right joint slots, and
    ``VerticalFlip`` is intentionally not relabeled.

    Args:
        pipeline: The just-executed AugmentationSequential.
        batch_size: Number of images in the batch.
        device: Device holding the batch.

    Returns:
        Boolean ``[B]`` tensor marking odd horizontal-flip parity.

    Raises:
        RuntimeError: If the pipeline contains a horizontal flip but exposed no horizontal-flip draws, so paired
            joints cannot be relabeled safely.

    Examples:
        >>> from rfdetr.datasets.kornia_transforms import build_kornia_pipeline
        >>> pipeline = build_kornia_pipeline({"VerticalFlip": {"p": 1.0}}, 16, with_keypoints=True)
        >>> keypoint_horizontal_flip_mask(pipeline, 2, torch.device("cpu")).tolist()
        [False, False]
    """
    from kornia.augmentation import RandomHorizontalFlip

    flipped = torch.zeros(batch_size, dtype=torch.bool, device=device)
    found = False
    for item in _sampled_param_items(pipeline):
        if item.name.startswith("RandomHorizontalFlip_"):
            found = True
            flipped ^= item.data["batch_prob"].to(device=device, dtype=torch.bool)
    has_horizontal_flip = any(isinstance(child, RandomHorizontalFlip) for child in pipeline.children())
    if has_horizontal_flip and not found:
        raise RuntimeError("Kornia did not expose horizontal-flip draws; cannot safely relabel paired keypoints")
    return flipped


def _sampled_param_items(pipeline: Any) -> list[Any]:
    """Return the per-transform parameters Kornia sampled on the pipeline's last forward pass.

    Kornia exposes them only through the private ``AugmentationSequential._params`` attribute, a list of
    ``ParamItem`` entries named ``<TransformClass>_<index>``. Reading it here keeps that private-API dependency in one
    place.

    Args:
        pipeline: A Kornia ``AugmentationSequential``.

    Returns:
        The sampled ``ParamItem`` entries; empty before the first forward pass.
    """
    return list(getattr(pipeline, "_params", None) or [])


def unpack_boxes(
    boxes_aug: Tensor,
    valid: Tensor,
    targets: list[dict[str, Any]],
    image_height: int,
    image_width: int,
    masks_aug: Tensor | None = None,
    keypoints_aug: Tensor | None = None,
    keypoint_visibility: Tensor | None = None,
    keypoint_flip_pairs: list[int] | None = None,
    keypoint_flip_mask: Tensor | None = None,
) -> list[dict[str, Any]]:
    """Unpack augmented boxes, masks and keypoints, removing zero-area instances.

    After Kornia augmentation the padded ``[B, N_max, 4]`` tensor is unpacked back into per-image target dicts.  Boxes
    are clamped to ``[0, W] x [0, H]`` and any that collapse to zero area are removed along with their corresponding
    ``labels``, ``area``, ``iscrowd``, and (if provided) ``masks`` entries.

    Keypoint visibility is decided once, from the final coordinates after every augmentation op has run; it is not
    tracked per op. A joint that one op moves outside the image and a later op moves back inside therefore keeps its
    original visibility. This matches the default Albumentations CPU path, which also judges joints only on the
    pipeline's final output.

    Args:
        boxes_aug: Augmented boxes tensor ``[B, N_max, 4]`` in xyxy format.
        valid: Boolean mask ``[B, N_max]`` from :func:`collate_boxes`.
        targets: Original target dicts; each dict is shallow-copied before
            modification — the input list itself is not mutated.
        image_height: Image height in pixels (for clamping).
        image_width: Image width in pixels (for clamping).
        masks_aug: Optional augmented masks tensor ``[B, N_max, H, W]``
            (float32) from Kornia.  When provided, masks are filtered by the same ``keep`` mask as boxes, thresholded at
            ``> 0.5`` to bool, and stored under ``"masks"`` in each output target dict.  When ``None``, any existing
            ``"masks"`` entry in the target dict is preserved unchanged.
        keypoints_aug: Optional augmented xy points ``[B, N_max * K, 2]`` in the same coordinate frame as
            *boxes_aug*; this function performs no frame shift, so a caller that moved points into Kornia's
            pixel-index frame must move them back before calling.
        keypoint_visibility: Original visibility values ``[B, N_max, K]``.
        keypoint_flip_pairs: Flat left/right index pairs for slot relabeling.
        keypoint_flip_mask: Per-image horizontal-flip draws ``[B]``.

    Returns:
        A new list of target dicts with updated ``boxes``, ``labels``, ``area``, ``iscrowd``, and (when *masks_aug* is
        given) ``masks`` entries. When *keypoints_aug* is given, each dict also gets ``keypoints`` ``[N_kept, K, 3]``
        in the same coordinate frame as *keypoints_aug* (no frame shift is applied here): rows follow the same
        ``keep`` mask as boxes, and a joint whose xy falls outside ``[0, W] x [0, H]`` or whose visibility is
        ``<= 0`` is zeroed entirely (x, y and v). On images whose *keypoint_flip_mask* entry is set, joint slots are
        then swapped per *keypoint_flip_pairs*.

    Raises:
        ValueError: If *keypoints_aug* is given without *keypoint_visibility*, or its batch and point dimensions
            do not equal ``(B, N_max * K)`` for the padded box count and the joint count ``K`` of
            *keypoint_visibility*.
    """
    if masks_aug is not None:
        assert masks_aug.shape[:2] == valid.shape, (
            f"masks_aug batch/n_max dims {tuple(masks_aug.shape[:2])} must match "
            f"valid shape {tuple(valid.shape)}; ensure collate_masks is called with "
            "n_max=valid.shape[1] from collate_boxes"
        )
    _check_keypoint_inputs(keypoints_aug, keypoint_visibility, valid)
    flip_flags: list[bool] = []
    flip_permutation: list[int] = []
    if keypoint_flip_pairs and keypoint_flip_mask is not None and keypoint_visibility is not None:
        # Read every per-image flip draw with one device sync, and none at all when no pairs are configured.
        flip_flags = keypoint_flip_mask.tolist()
        flip_permutation = keypoint_flip_permutation(keypoint_flip_pairs, keypoint_visibility.shape[2])
    new_targets: list[dict[str, Any]] = []
    for i, t in enumerate(targets):
        t = t.copy()
        n_orig = t["boxes"].shape[0]

        if n_orig == 0 or valid.shape[1] == 0:
            new_targets.append(t)
            continue

        # Extract valid boxes for this image
        v = valid[i, :n_orig]
        boxes_i = boxes_aug[i, :n_orig]

        # Clamp to image boundaries
        boxes_i = boxes_i.clone()
        boxes_i[:, 0].clamp_(min=0, max=image_width)
        boxes_i[:, 1].clamp_(min=0, max=image_height)
        boxes_i[:, 2].clamp_(min=0, max=image_width)
        boxes_i[:, 3].clamp_(min=0, max=image_height)

        # Remove zero-area boxes (after clamping)
        widths = boxes_i[:, 2] - boxes_i[:, 0]
        heights = boxes_i[:, 3] - boxes_i[:, 1]
        keep = v & (widths > 0) & (heights > 0)

        if masks_aug is not None:
            boxes_i, keep = _sync_boxes_with_masks(
                boxes_i, keep, masks_aug[i, :n_orig] > _MASK_BINARIZE_THRESHOLD, t.get("masks")
            )

        original_target = t
        t = _filter_per_instance_fields(t, keep, boxes_i[keep])
        if masks_aug is None and "masks" in original_target:
            t["masks"] = original_target["masks"]
        if keypoints_aug is None and "keypoints" in original_target:
            t["keypoints"] = original_target["keypoints"]
        if masks_aug is not None:
            masks_i = masks_aug[i, :n_orig]  # [N_orig, H, W]
            t["masks"] = masks_i[keep] > _MASK_BINARIZE_THRESHOLD
        if keypoints_aug is not None and keypoint_visibility is not None:
            k = keypoint_visibility.shape[2]
            t["keypoints"] = _unpack_image_keypoints(
                keypoints_aug[i].reshape(valid.shape[1], k, 2)[:n_orig][keep],
                keypoint_visibility[i, :n_orig][keep],
                image_height,
                image_width,
                flip_permutation if flip_flags and flip_flags[i] else None,
            )

        new_targets.append(t)

    return new_targets


def _sync_boxes_with_masks(
    boxes: Tensor, keep: Tensor, masks_aug: Tensor, masks_in: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Re-derive boxes from augmented masks and drop instances whose mask left the canvas.

    Kornia moves a box by its corners only, so after a rotation the box drifts from its mask, and a partly visible box
    can survive around an empty mask. For every instance whose input mask had foreground, the box becomes the tight
    extent of the augmented mask (exclusive end) and an empty augmented mask drops the instance. Box-only instances
    (empty input mask) keep the Kornia box.

    Args:
        boxes: Clamped augmented boxes ``[N, 4]`` in xyxy format.
        keep: Boolean keep flags ``[N]`` from the box checks.
        masks_aug: Binarized augmented masks ``[N, H, W]``.
        masks_in: Input masks ``[N, H, W]`` from the target, or ``None`` when absent.

    Returns:
        Tuple of boxes ``[N, 4]`` and keep flags ``[N]``.

    Examples:
        >>> masks = torch.zeros(2, 10, 10, dtype=torch.bool)
        >>> masks[0, 2:5, 3:8] = True
        >>> boxes = torch.tensor([[0.0, 0.0, 9.0, 9.0], [0.0, 0.0, 4.0, 4.0]])
        >>> out_boxes, keep = _sync_boxes_with_masks(boxes, torch.tensor([True, True]), masks, masks.clone())
        >>> out_boxes[0].tolist(), keep.tolist()
        ([3.0, 2.0, 8.0, 5.0], [True, True])
    """
    if masks_in is None or masks_in.shape[0] != masks_aug.shape[0]:
        return boxes, keep
    height, width = masks_aug.shape[1:]
    rows = masks_aug.any(dim=2)
    cols = masks_aug.any(dim=1)
    has_foreground = rows.any(dim=1)
    y_min = rows.int().argmax(dim=1)
    y_max = height - rows.flip(1).int().argmax(dim=1)
    x_min = cols.int().argmax(dim=1)
    x_max = width - cols.flip(1).int().argmax(dim=1)
    mask_boxes = torch.stack([x_min, y_min, x_max, y_max], dim=1).to(boxes.dtype)
    had_mask = masks_in.to(masks_aug.device).flatten(1).any(dim=1)
    boxes = torch.where((had_mask & has_foreground)[:, None], mask_boxes, boxes)
    return boxes, keep & (~had_mask | has_foreground)


def _check_keypoint_inputs(keypoints_aug: Tensor | None, keypoint_visibility: Tensor | None, valid: Tensor) -> None:
    """Check that augmented keypoints line up with the padded boxes and the visibility tensor.

    Args:
        keypoints_aug: Augmented xy points ``[B, N_max * K, 2]``, or ``None`` when keypoints are not transported.
        keypoint_visibility: Visibility ``[B, N_max, K]`` from :func:`collate_keypoints`.
        valid: Boolean mask ``[B, N_max]`` from :func:`collate_boxes`.

    Raises:
        ValueError: If *keypoints_aug* is given without *keypoint_visibility*, or its batch and point dimensions
            do not equal ``(B, N_max * K)``.
    """
    if keypoints_aug is None:
        return
    if keypoint_visibility is None or keypoints_aug.shape[:2] != (
        valid.shape[0],
        valid.shape[1] * keypoint_visibility.shape[2],
    ):
        raise ValueError("keypoints_aug and keypoint_visibility must match the padded box and joint counts")


def _unpack_image_keypoints(
    xy: Tensor,
    visibility: Tensor,
    image_height: int,
    image_width: int,
    flip_permutation: list[int] | None,
) -> Tensor:
    """Rebuild one image's ``[N, K, 3]`` keypoints after augmentation.

    Visibility is decided once, from the final coordinates only: a joint is zeroed entirely (x, y and v) when it lies
    outside ``[0, W] x [0, H]`` or its visibility is ``<= 0``.

    Args:
        xy: Augmented joint coordinates ``[N, K, 2]`` of the kept instances.
        visibility: Original visibility ``[N, K]`` of the kept instances.
        image_height: Augmented image height in pixels.
        image_width: Augmented image width in pixels.
        flip_permutation: Joint-slot permutation from :func:`keypoint_flip_permutation` when this image was
            horizontally flipped, else ``None``.

    Returns:
        Float tensor ``[N, K, 3]`` of ``(x, y, v)`` rows.
    """
    keypoints = torch.cat((xy, visibility.unsqueeze(-1)), dim=-1)
    inside = (xy[..., 0] >= 0) & (xy[..., 0] <= image_width) & (xy[..., 1] >= 0) & (xy[..., 1] <= image_height)
    keypoints = keypoints.masked_fill((~inside | (visibility <= 0)).unsqueeze(-1), 0)
    if flip_permutation is not None:
        keypoints = keypoints[:, flip_permutation]
    return keypoints
