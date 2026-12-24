# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Copied and modified from LW-DETR (https://github.com/Atten4Vis/LW-DETR)
# Copyright (c) 2024 Baidu. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# ------------------------------------------------------------------------
# Copied from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
"""Image transform pipelines of the COCO-format datasets."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, TypeAlias

import torch
from torchvision.transforms.v2 import ToDtype, ToImage, functional

from rfdetr.datasets._aug_utils import _warn_keypoint_hflip_disabled
from rfdetr.datasets._torchvision import (
    Compose,
    RandomChoice,
    RandomHorizontalFlip,
    RandomResize,
    RandomSelect,
    RandomSizedCrop,
    Resize,
)
from rfdetr.datasets.aug_configs import AUG_CONFIG
from rfdetr.datasets.kornia_transforms import (
    KorniaPreResize,
    _pixel_affine_requires_albumentations,
    split_aug_config_for_gpu,
)
from rfdetr.datasets.transforms import AlbumentationsWrapper, Normalize
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import as_pair

logger = get_logger()


_COCO_MAX_SIZE = 1333


#: A resolution or resize target: a side length, or ``(height, width)``.
_Resolution: TypeAlias = int | tuple[int, int]


def compute_multi_scale_scales(
    resolution: _Resolution,
    expanded_scales: bool = False,
    patch_size: int = 16,
    num_windows: int = 4,
) -> list[_Resolution]:
    """Return the multi-scale training scales around *resolution*.

    Scales are whole multiples of ``patch_size * num_windows``, so each one can be split into patches and windows. For
    a ``(height, width)`` resolution the shorter side takes the same steps as a side length would, and the longer side
    follows it at the resolution's aspect ratio, rounded to a whole multiple.

    Args:
        resolution: Base resolution: a side length, or ``(height, width)``.
        expanded_scales: Whether to widen the range of scales.
        patch_size: Model patch size.
        num_windows: Windows per spatial dimension.

    Returns:
        Side lengths for an ``int`` resolution, or ``(height, width)`` pairs for a pair, in increasing order.

    Examples:
        >>> compute_multi_scale_scales(512)
        [320, 384, 448, 512, 576, 640, 704, 768]
        >>> compute_multi_scale_scales((384, 768))[:2]
        [(192, 384), (256, 512)]
    """
    block_size = patch_size * num_windows
    offsets = [-3, -2, -1, 0, 1, 2, 3, 4] if not expanded_scales else [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
    if isinstance(resolution, int):
        # round to the nearest multiple of 4*patch_size to enable both patching and windowing
        proposed_scales = [(resolution // block_size + offset) * block_size for offset in offsets]
        return [scale for scale in proposed_scales if scale >= block_size * 2]  # ensure minimum image size

    height, width = as_pair(resolution)
    short_side, long_side = min(height, width), max(height, width)
    proposed_pairs: list[_Resolution] = []
    for offset in offsets:
        short_blocks = short_side // block_size + offset
        if short_blocks < 2:  # ensure minimum image size
            continue
        short_scale = short_blocks * block_size
        long_scale = round(short_blocks * long_side / short_side) * block_size
        proposed_pairs.append((short_scale, long_scale) if height <= width else (long_scale, short_scale))
    return proposed_pairs


def draft_size_for_transforms(
    image_set: str,
    resolution: _Resolution,
    *,
    multi_scale: bool = False,
    expanded_scales: bool = False,
    patch_size: int = 16,
    num_windows: int = 4,
    scale_jitter: bool = False,
    include_masks: bool = False,
) -> int | None:
    """Return the source extent below which the transform pipeline starts losing detail.

    :meth:`CocoDetection._decode_image` passes this to the decoder, which applies the reduction ``PIL.Image.draft``
    would pick, so JPEG sources far larger than the training resolution are decoded at a reduced DCT scale instead of at
    full size. ``draft`` never returns an image smaller than the requested box, so the box preserves the largest
    direct-resize target. Scale jitter also preserves its 600-pixel pre-crop resize floor, avoiding an extra upsample
    after JPEG decoding.

    Two cases return ``None`` (decode at full resolution):

    * Non-train splits.  :class:`~rfdetr.evaluation.coco_eval.CocoEvaluator` scores predictions against the unscaled
      annotation file, so a reduced decode would shift ``orig_size`` and mis-scale every prediction.
    * Mask datasets.  RLE ``segmentation`` cannot be rescaled by :func:`scale_coco_annotation`.

    Args:
        image_set: Dataset split name.  Only ``"train"`` is decoded at a reduced scale.
        resolution: Base resolution the split is built for: a side length, or ``(height, width)``. A pair counts
            as its longer side, the largest extent a resize can ask of either source axis.
        multi_scale: Whether multi-scale training is enabled.
        expanded_scales: Whether the multi-scale range is widened.
        patch_size: Patch size used to derive multi-scale candidates.
        num_windows: Window count used to derive multi-scale candidates.
        scale_jitter: Whether the training crop branch can resize the short side to 600 pixels.
        include_masks: Whether the dataset decodes segmentation masks.

    Returns:
        Minimum extent, in pixels, that a decoded image must retain on both axes, or ``None`` to decode at full size.

    Examples:
        >>> draft_size_for_transforms("val", 512) is None
        True
        >>> draft_size_for_transforms("train", 512, include_masks=True) is None
        True
        >>> draft_size_for_transforms("train", 512)
        512
        >>> draft_size_for_transforms("train", 512, multi_scale=True)
        768
        >>> draft_size_for_transforms("train", (384, 768))
        768
    """
    if image_set != "train" or include_masks:
        return None
    scales: Sequence[_Resolution] = (
        compute_multi_scale_scales(resolution, expanded_scales, patch_size, num_windows)
        if multi_scale
        else [resolution]
    )
    direct_branch_size = max(max(as_pair(scale)) for scale in scales)
    return max(direct_branch_size, 600) if scale_jitter else direct_branch_size


def _random_sized_crop_config(height: int, width: int) -> dict[str, Any]:
    """Return the random-sized-crop entry whose crop has the aspect ratio of its ``(height, width)`` output.

    The 384-600 range bounds the crop's shorter side, so a square output keeps the historical ``RandomSizedCrop``
    entry and a pair is not stretched from a square crop. A pair takes ``AspectRandomSizedCrop``, which shrinks both
    sides of a crop that does not fit the image by one factor, where ``RandomSizedCrop`` clips each side on its own.

    Args:
        height: Output height in pixels.
        width: Output width in pixels.

    Returns:
        A single-key Albumentations config entry.

    Examples:
        >>> _random_sized_crop_config(640, 640)
        {'RandomSizedCrop': {'min_max_height': [384, 600], 'height': 640, 'width': 640}}
        >>> _random_sized_crop_config(768, 384)["AspectRandomSizedCrop"]["min_max_height"]
        [768, 1200]
    """
    name = "RandomSizedCrop"
    params: dict[str, Any] = {"min_max_height": [384, 600], "height": height, "width": width}
    if height != width:
        # Albumentations samples the crop height; scale the range so it bounds the shorter side of a tall crop.
        scale = max(height / width, 1.0)
        params["min_max_height"] = [round(384 * scale), round(600 * scale)]
        params["w2h_ratio"] = width / height
        # A crop clipped on one side only would change its aspect ratio and be stretched to the pair.
        name = "AspectRandomSizedCrop"
    return {name: params}


def _build_train_resize_config(
    scales: Sequence[_Resolution],
    *,
    square: bool,
    max_size: int | None = None,
    scale_jitter: bool = True,
) -> list[dict[str, Any]]:
    """Build the training resize pipeline as an Albumentations config list.

    Expresses the ``RandomSelect(resize_a, Compose([resize_b1, crop, resize_b2]))`` pattern as a config-driven
    ``OneOf``/``Sequential`` for use with :meth:`AlbumentationsWrapper.from_config`.

    Two branches are selected with equal probability:

    - **Option A** – direct resize to the target scale(s).
    - **Option B** – resize to an intermediate scale (400/500/600 px), crop,
      then resize to the target scale.

    Divisibility padding (rounding ``H``/``W`` up to a multiple of ``patch_size * num_windows``) is handled by the batch
    collator via :func:`~rfdetr.utilities.tensors.make_collate_fn`, not here.

    Args:
        scales: Target resize scales in pixels, each a side length or a ``(height, width)`` pair.
        square: If ``True``, resize to exactly the target scale using ``A.Resize``
            (one random scale from *scales*): a square for a side length, ``(height, width)`` for a pair.  If
            ``False``, preserve aspect ratio using ``A.SmallestMaxSize`` with an optional long-side cap; a pair then
            counts as its shorter side, exactly as that side length would.
        max_size: Maximum long-side size for non-square resizes.  Defaults to
            ``1333`` when *square* is ``False``.
        scale_jitter: If ``True`` (default), both Option A and Option B are randomly
            selected.  If ``False``, only Option A (direct resize) is used — no random crop.

    Returns:
        A single-element list. By default the entry wraps a ``OneOf`` over both
        branches; when ``scale_jitter=False``, the entry is Option A directly.
    """
    pairs = [as_pair(scale) for scale in scales]
    if square:
        option_a: dict[str, Any] = {
            "OneOf": {
                "transforms": [{"Resize": {"height": h, "width": w}} for h, w in pairs],
            }
        }
        option_b: dict[str, Any] = {
            "Sequential": {
                "transforms": [
                    {"SmallestMaxSize": {"max_size": [400, 500, 600]}},
                    {
                        "OneOf": {
                            "transforms": [_random_sized_crop_config(h, w) for h, w in pairs],
                        }
                    },
                ]
            }
        }
    else:
        cap = max_size or _COCO_MAX_SIZE
        # The aspect-preserving pipeline treats a (height, width) scale as its shorter side, in both branches.
        short_sides = [min(pair) for pair in pairs]
        # SmallestMaxSize accepts a list and picks randomly — no OneOf needed
        size_param: Any = short_sides[0] if len(short_sides) == 1 else short_sides
        option_a = {
            "Sequential": {
                "transforms": [
                    {"SmallestMaxSize": {"max_size": size_param}},
                    # CappedLongestMaxSize only shrinks (never upscales) -- a plain LongestMaxSize would force
                    # every image's longest side up to `cap`, silently inflating training resolution far beyond
                    # `size_param` whenever the aspect ratio keeps the long side below `cap` after SmallestMaxSize.
                    {"CappedLongestMaxSize": {"max_size": cap}},
                ]
            }
        }
        # DETR-style crop branch: resize the short side to 400/500/600, then take a ``RandomSizedCrop`` that resizes
        # the crop *directly* to the target scale (via a per-scale ``OneOf``, mirroring the square path). This removes
        # the previous fixed 384x384 intermediate hop -- the crop was resampled to 384 and then resized again to the
        # target, a wasteful downscale-then-upscale. ``min_max_height`` upper bound matches the maximum SmallestMaxSize
        # value (600): when the sampled scale is smaller (e.g. 400), albumentations clamps the crop to the image height,
        # effectively giving a full-image crop — this is the original DETR recipe behaviour and preserves training
        # diversity (zoom-out variety) across the full SmallestMaxSize range.
        option_b = {
            "Sequential": {
                "transforms": [
                    {"SmallestMaxSize": {"max_size": [400, 500, 600]}},
                    {
                        "OneOf": {
                            "transforms": [
                                {"RandomSizedCrop": {"min_max_height": [384, 600], "height": s, "width": s}}
                                for s in (min(side, cap) for side in short_sides)
                            ],
                        }
                    },
                ]
            }
        }

    if not scale_jitter:
        return [option_a]

    return [{"OneOf": {"transforms": [option_a, option_b]}}]


def _build_train_resize_transforms(
    scales: Sequence[_Resolution],
    *,
    square: bool,
    max_size: Optional[int] = None,
    scale_jitter: bool = True,
    recompute_boxes_from_masks: bool = True,
) -> Compose | RandomChoice | RandomResize | RandomSelect:
    """Build the default torchvision-native training resize pipeline.

    Args:
        scales: Candidate target scales, each a side length or a ``(height, width)`` pair.
        square: Whether to resize to exactly the target scale instead of preserving the aspect ratio. When
            ``False``, a pair counts as its shorter side, exactly as that side length would.
        max_size: Optional maximum long-side size for non-square resizing.
        scale_jitter: If ``True`` (default), randomly picks between a direct resize
            (Option A) and a resize → crop → resize sequence (Option B). If ``False``,
            only Option A is used — no random crop.
        recompute_boxes_from_masks: Use tight mask bounds after the crop.

    Returns:
        Random two-branch resize transform matching the historical DETR-style pipeline,
        or just Option A when ``scale_jitter=False``.
    """
    pairs = [as_pair(scale) for scale in scales]
    if square:
        square_resize = RandomChoice([Resize(pair) for pair in pairs])
        if not scale_jitter:
            return square_resize
        resize_b = Compose(
            [
                RandomResize([400, 500, 600]),
                RandomChoice(
                    [
                        RandomSizedCrop((384, 600), pair, recompute_boxes_from_masks=recompute_boxes_from_masks)
                        for pair in pairs
                    ],
                ),
            ]
        )
        return RandomSelect(square_resize, resize_b)

    cap = max_size or _COCO_MAX_SIZE
    # The aspect-preserving pipeline treats a (height, width) scale as its shorter side, in both branches.
    short_sides = [min(pair) for pair in pairs]
    resize = RandomResize(short_sides, max_size=cap)
    if not scale_jitter:
        return resize
    # Resize each crop directly to the selected target scale, capped as the removed final RandomResize did. Previously
    # the crop was resized to a fixed 384x384 output and then resized again to `scales`, needlessly resampling it twice.
    # The Albumentations backend already dropped that extra hop (see _build_train_resize_config), so both backends now
    # express the same recipe while retaining the historical non-square maximum size.
    capped_scales = [min(scale, cap) for scale in short_sides]
    resize_b = Compose(
        [
            RandomResize([400, 500, 600]),
            RandomChoice(
                [
                    RandomSizedCrop((384, 600), (scale, scale), recompute_boxes_from_masks=recompute_boxes_from_masks)
                    for scale in capped_scales
                ]
            ),
        ]
    )
    return RandomSelect(resize, resize_b)


def _pad_small_crops(transform: Any) -> Any:
    """Pad only when a fixed-size Albumentations crop is selected and the image is too small."""
    children = getattr(transform, "transforms", None)
    if children is not None:
        transform.transforms = [_pad_small_crops(child) for child in children]
        return transform

    name = type(transform).__name__
    if name in {"RandomCrop", "CenterCrop", "CropNonEmptyMaskIfExists"}:
        height, width = transform.height, transform.width
    elif name == "Crop":
        height, width = transform.y_max, transform.x_max
    elif name == "RandomSizedCrop":
        height = transform.min_max_height[1]
        width = int(height * transform.w2h_ratio)
    else:
        return transform
    if getattr(transform, "pad_if_needed", False):
        return transform

    # A container shares the crop's probability so padding is skipped whenever the crop is skipped.
    import albumentations as alb

    probability = transform.p
    transform.p = 1.0
    return alb.Sequential(
        [alb.PadIfNeeded(min_height=height, min_width=width, border_mode=0, p=1.0), transform], p=probability
    )


def _requires_source_geometry(transform: Any) -> bool:
    """Detect rotation or perspective inside an Albumentations container."""
    children = getattr(transform, "transforms", None)
    if children is not None:
        return any(_requires_source_geometry(child) for child in children)
    return type(transform).__name__ in {
        "Rotate",
        "SafeRotate",
        "RandomRotate90",
        "D4",
        "SquareSymmetry",
        "ShiftScaleRotate",
        "Affine",
        "Perspective",
    }


class _PrepareImageForTransfer:
    """Keep byte images compact and preserve floating-point CPU augmentation results.

    Args:
        gpu_postprocess: Leave target coordinates in pixels for batch-side augmentation.

    Examples:
        >>> pixels = torch.zeros(3, 8, 8, dtype=torch.uint8)
        >>> _PrepareImageForTransfer(False)(pixels, {})[0].dtype
        torch.uint8
    """

    def __init__(self, gpu_postprocess: bool) -> None:
        self.gpu_postprocess = gpu_postprocess
        self.normalize = Normalize()

    def __call__(
        self, image: torch.Tensor, target: dict[str, Any] | None
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Prepare one training image and its annotations before collation.

        Args:
            image: CHW image tensor, either ``uint8`` or already converted to another dtype by an earlier transform.
            target: Annotations in pixel coordinates, or ``None``.

        Returns:
            Tuple of ``(image, target)``. A ``uint8`` image keeps its dtype and any other image becomes ``float32``.
            With ``gpu_postprocess`` nothing is normalized and the annotations stay in pixels. Otherwise the
            annotations are normalized, and so are the pixels of an image that was not ``uint8``.
        """
        if image.dtype != torch.uint8:
            image = functional.to_dtype(image, torch.float32, scale=True)
            if not self.gpu_postprocess:
                return self.normalize(image, target)
        if self.gpu_postprocess:
            return image, target
        return image, Normalize.targets(image, target)


def _build_albumentations_pipeline(
    image_set: str,
    resolution: _Resolution,
    scales: Sequence[_Resolution],
    *,
    square: bool,
    aug_config: Optional[Dict[str, Dict[str, Any]]],
    scale_jitter: bool = True,
    gpu_postprocess: bool,
    uint8_transfer: bool = False,
    keypoint_flip_pairs: Optional[List[int]],
) -> Compose:
    """Build the legacy Albumentations-backed transform pipeline for custom configs.

    Args:
        image_set: Dataset split name.
        resolution: Target resolution: a side length, or ``(height, width)``.
        scales: Candidate train resize scales.
        square: Whether to resize directly to the selected training scale or evaluation resolution without
            preserving the aspect ratio.
        aug_config: Custom Albumentations config. The ordered prefix through the last source-geometry transform runs
            before resizing; earlier fixed-size crops pad images that are too small.
        scale_jitter: If ``True`` (default), the training resize pipeline randomly picks between
            a direct resize (Option A) and a resize → crop → resize sequence (Option B). Set to
            ``False`` to use Option A only — no random crop.
        uint8_transfer: Keep byte-valued training images in uint8 until device transfer.
        gpu_postprocess: Whether GPU augmentation/normalization will run later.
        keypoint_flip_pairs: Keypoint left/right swap pairs.

    Returns:
        Transform pipeline.
    """
    to_image = ToImage()
    to_float = ToDtype(torch.float32, scale=True)
    normalize = Normalize()

    if image_set == "train":
        resize_wrappers = AlbumentationsWrapper.from_config(
            _build_train_resize_config(
                scales,
                square=square,
                max_size=None if square else _COCO_MAX_SIZE,
                scale_jitter=scale_jitter,
            )
        )
        pipeline: list[Any] = []
        if not gpu_postprocess:
            aug_wrappers = AlbumentationsWrapper.from_config(
                aug_config if aug_config is not None else AUG_CONFIG,
                keypoint_flip_pairs=keypoint_flip_pairs,
            )
            # Keep configured order through the final source-geometry transform; later transforms retain their
            # original post-resize pixel scale and crop dimensions.
            split = max(
                (
                    index + 1
                    for index, wrapper in enumerate(aug_wrappers)
                    if _requires_source_geometry(wrapper.transform)
                ),
                default=0,
            )
            for wrapper in aug_wrappers[:split]:
                wrapper.transform = _pad_small_crops(wrapper.transform)
            pipeline += aug_wrappers[:split]
            pipeline += resize_wrappers
            pipeline += aug_wrappers[split:]
        else:
            pipeline += resize_wrappers
        if uint8_transfer:
            return Compose([*pipeline, to_image, _PrepareImageForTransfer(gpu_postprocess)])
        pipeline += [to_image, to_float]
        if not gpu_postprocess:
            pipeline += [normalize]
        return Compose(pipeline)

    height, width = as_pair(resolution)
    if square or image_set == "val_speed":
        resize_wrappers = AlbumentationsWrapper.from_config([{"Resize": {"height": height, "width": width}}])
        return Compose([*resize_wrappers, to_image, to_float, normalize])

    resize_wrappers = AlbumentationsWrapper.from_config(
        [
            {"SmallestMaxSize": {"max_size": min(height, width)}},
            # CappedLongestMaxSize only shrinks (never upscales) -- see the matching comment in
            # _build_train_resize_config's option_a.
            {"CappedLongestMaxSize": {"max_size": _COCO_MAX_SIZE}},
        ]
    )
    return Compose([*resize_wrappers, to_image, to_float, normalize])


def _build_torchvision_pipeline(
    image_set: str,
    resolution: _Resolution,
    scales: Sequence[_Resolution],
    *,
    square: bool,
    aug_config: Optional[Dict[str, Dict[str, Any]]],
    scale_jitter: bool = True,
    gpu_postprocess: bool,
    uint8_transfer: bool = False,
    keypoint_flip_pairs: Optional[List[int]],
    pre_resize_aug_config: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Compose:
    """Build the default torchvision-native transform pipeline.

    Args:
        image_set: Dataset split name.
        resolution: Target resolution: a side length, or ``(height, width)``.
        scales: Candidate train resize scales.
        square: Whether to resize directly to the selected training scale or evaluation resolution without
            preserving the aspect ratio.
        aug_config: ``None`` for default augmentation, ``{}`` to drop the horizontal flip; the resize transforms still
            apply.
        scale_jitter: If ``True`` (default), the training resize pipeline randomly picks between
            a direct resize (Option A) and a resize → crop → resize sequence (Option B). Set to
            ``False`` to use Option A only — no random crop.
        uint8_transfer: Keep byte-valued training images in uint8 until device transfer.
        gpu_postprocess: Whether GPU augmentation/normalization will run later.
        keypoint_flip_pairs: Keypoint left/right swap pairs.
        pre_resize_aug_config: Kornia augmentation prefix to apply on the CPU before resizing, on the train split only.

    Returns:
        Transform pipeline.
    """
    to_image = ToImage()
    to_float = ToDtype(torch.float32, scale=True)
    normalize = Normalize()

    if image_set == "train":
        if aug_config is None:
            warnings.warn(
                "RF-DETR has changed the default training augmentation backend from "
                "Albumentations (cv2 INTER_LINEAR, no antialias) to torchvision "
                "(BILINEAR + antialias=True). Pixel values will differ slightly from "
                "previous versions; mAP may drift on existing benchmarks. "
                "To restore the previous behaviour, install rfdetr[augment] and "
                "pass aug_config=AUG_CONFIG from rfdetr.datasets.aug_configs.",
                UserWarning,
                stacklevel=4,
            )
        pipeline: list[Any] = []
        if pre_resize_aug_config:
            # Keep Kornia semantics unless the pixel-affine options need Albumentations' richer implementation.
            if _pixel_affine_requires_albumentations(pre_resize_aug_config):
                entries = list(pre_resize_aug_config.items())
                affine_index = next(index for index, (name, _) in enumerate(entries) if name == "Affine")
                before = dict(entries[:affine_index])
                after = dict(entries[affine_index + 1 :])
                affine = dict(entries[affine_index][1])
                if before:
                    pipeline.append(KorniaPreResize(before, resolution, keypoint_flip_pairs))
                    # Albumentations uses byte-scale fill on PIL input but receives floats after Kornia.
                    if "fill" in affine:
                        fill = affine["fill"]
                        affine["fill"] = (
                            tuple(value / 255 for value in fill) if isinstance(fill, (list, tuple)) else fill / 255
                        )
                pipeline += AlbumentationsWrapper.from_config(
                    {"Affine": affine}, keypoint_flip_pairs=keypoint_flip_pairs, strict=True
                )
                if after:
                    pipeline.append(KorniaPreResize(after, resolution, keypoint_flip_pairs))
            else:
                pipeline.append(KorniaPreResize(pre_resize_aug_config, resolution, keypoint_flip_pairs))
        # Kornia derives tight boxes after augmentation. Keep the clipped fallback in case the CPU resize
        # removes the remaining mask pixels before Kornia sees them.
        pipeline.append(
            _build_train_resize_transforms(
                scales,
                square=square,
                max_size=None if square else _COCO_MAX_SIZE,
                scale_jitter=scale_jitter,
                recompute_boxes_from_masks=not gpu_postprocess,
            )
        )
        if aug_config is None and not gpu_postprocess:
            if keypoint_flip_pairs is not None and not keypoint_flip_pairs:
                # Keypoint pipeline with no flip pairs defined: mirror the Albumentations path's
                # filter_keypoint_hflip_augmentations and drop the flip entirely instead of
                # applying it, since RandomHorizontalFlip.__call__ has no way to relabel
                # left/right joints without the pairs (see #1122 for the Albumentations-side fix
                # this mirrors).
                _warn_keypoint_hflip_disabled("RandomHorizontalFlip", logger.warning, editable_config=False)
            else:
                pipeline.append(RandomHorizontalFlip(p=0.5, keypoint_flip_pairs=keypoint_flip_pairs))
        if uint8_transfer:
            return Compose([*pipeline, to_image, _PrepareImageForTransfer(gpu_postprocess)])
        pipeline += [to_image, to_float]
        if not gpu_postprocess:
            pipeline += [normalize]
        return Compose(pipeline)

    height, width = as_pair(resolution)
    if square or image_set == "val_speed":
        return Compose([Resize((height, width)), to_image, to_float, normalize])
    return Compose([RandomResize([min(height, width)], max_size=_COCO_MAX_SIZE), to_image, to_float, normalize])


def _route_transforms(
    image_set: str,
    resolution: _Resolution,
    scales: Sequence[_Resolution],
    *,
    square: bool,
    aug_config: Optional[Dict[str, Dict[str, Any]]],
    scale_jitter: bool = True,
    gpu_postprocess: bool,
    uint8_transfer: bool = False,
    keypoint_flip_pairs: Optional[List[int]],
) -> Compose:
    """Route transform construction to Albumentations or torchvision backend.

    On the Kornia GPU path (``gpu_postprocess=True``) the geometric ``aug_config`` entries run on the CPU before
    the resize — applying them on the GPU after the square resize would produce shapes no camera produces
    (roboflow/rf-detr#1769) — while the remaining entries run on the GPU pipeline built by
    :meth:`rfdetr.training.module_data.RFDETRDataModule._setup_kornia_pipeline` from the same split (see
    :func:`rfdetr.datasets.kornia_transforms.split_aug_config_for_gpu`).

    Args:
        image_set: Dataset split name.
        resolution: Target resolution in pixels: a side length, or ``(height, width)``.
        scales: Candidate resize scales.
        square: Whether to use square resize.
        aug_config: Augmentation config; ``None`` or ``{}`` routes to torchvision.
        scale_jitter: If ``True`` (default), the training resize pipeline randomly picks between
            a direct resize (Option A) and a resize → crop → resize sequence (Option B). Set to
            ``False`` to use Option A only — no random crop.
        uint8_transfer: Keep byte-valued training images in uint8 until device transfer.
        gpu_postprocess: Whether GPU augmentation will run later.
        keypoint_flip_pairs: Keypoint left/right swap pairs.

    Returns:
        Composed transform pipeline.
    """
    if image_set == "train" and aug_config not in (None, {}) and not gpu_postprocess:
        return _build_albumentations_pipeline(
            image_set,
            resolution,
            scales,
            square=square,
            aug_config=aug_config,
            scale_jitter=scale_jitter,
            gpu_postprocess=gpu_postprocess,
            uint8_transfer=uint8_transfer,
            keypoint_flip_pairs=keypoint_flip_pairs,
        )
    if image_set == "train" and gpu_postprocess and aug_config is not None and aug_config != {}:
        pre_resize_aug_config, _gpu_aug_config = split_aug_config_for_gpu(aug_config)
        return _build_torchvision_pipeline(
            image_set,
            resolution,
            scales,
            square=square,
            aug_config=aug_config,
            scale_jitter=scale_jitter,
            gpu_postprocess=gpu_postprocess,
            uint8_transfer=uint8_transfer,
            keypoint_flip_pairs=keypoint_flip_pairs,
            pre_resize_aug_config=pre_resize_aug_config or None,
        )
    return _build_torchvision_pipeline(
        image_set,
        resolution,
        scales,
        square=square,
        aug_config=aug_config,
        scale_jitter=scale_jitter,
        gpu_postprocess=gpu_postprocess,
        uint8_transfer=uint8_transfer,
        keypoint_flip_pairs=keypoint_flip_pairs,
    )


def make_coco_transforms(
    image_set: str,
    resolution: _Resolution,
    multi_scale: bool = False,
    expanded_scales: bool = False,
    skip_random_resize: bool = False,
    patch_size: int = 16,
    num_windows: int = 4,
    aug_config: dict[str, dict[str, Any]] | None = None,
    scale_jitter: bool = True,
    gpu_postprocess: bool = False,
    keypoint_flip_pairs: list[int] | None = None,
    uint8_transfer: bool = False,
) -> Compose:
    """Build the standard COCO transform pipeline for a given dataset split.

    Returns a composed transform that resizes images to the target ``resolution`` (with optional multi-scale jitter),
    applies torchvision-native default augmentations during training, and normalises pixel values with ImageNet
    statistics. On the ``"train"`` split, ``gpu_postprocess`` and ``uint8_transfer`` can defer that normalisation to the
    device. Non-empty custom ``aug_config`` values continue to use the optional Albumentations path.

    For the ``"train"`` split the pipeline uses a two-branch ``OneOf`` between a direct resize and a resize →
    random-crop → resize sequence (built via :func:`_build_train_resize_config`). The augmentation prefix through the
    last source-geometry transform runs before that resize; remaining transforms run afterward. Fixed-size crops in
    the prefix pad small images before cropping. Normalisation, when this pipeline applies it, comes last.
    For ``"val"``, ``"test"``, and ``"val_speed"`` only resize and normalisation are applied — no augmentation.

    When *gpu_postprocess* is ``True``, the ``Normalize`` step is omitted from the ``"train"`` pipeline, and so are
    the augmentations, except the ``aug_config`` entries that must run before the resize (see ``gpu_postprocess``
    below). The ``RFDETRDataModule`` then applies the remaining augmentation and normalization on the device in
    ``on_after_batch_transfer`` instead.

    Args:
        image_set: Dataset split identifier — ``"train"``, ``"val"``, ``"test"``,
            or ``"val_speed"``.
        resolution: Target short-side resolution in pixels.  During validation the
            longest side is capped at 1333 px to preserve aspect ratio.  A ``(height, width)`` pair counts as its
            shorter side in every training and validation branch, the scale-jitter crop included, except for
            ``"val_speed"``, which resizes to exactly ``(height, width)``.
        multi_scale: If ``True``, sample the resize target from a range of scales
            computed by :func:`compute_multi_scale_scales` instead of using a single fixed size.
        expanded_scales: Passed to :func:`compute_multi_scale_scales`; broadens the
            scale range when ``multi_scale=True``.
        skip_random_resize: When ``multi_scale=True``, use only the largest scale
            and skip random selection among multiple scales.
        patch_size: Model patch size used by :func:`compute_multi_scale_scales` to
            ensure all candidate resolutions are compatible with the backbone.
        num_windows: Number of attention windows; used by
            :func:`compute_multi_scale_scales` to derive candidate resolutions.
        aug_config: Controls the training augmentation backend.  Three states are
            recognised:

            * ``None`` (default) — use the torchvision-native default augmentation
              (``RandomHorizontalFlip(p=0.5)``, gated by ``keypoint_flip_pairs`` —
              see below).  See the ``UserWarning`` emitted at runtime for details
              of this behaviour change.
            * ``{}`` (empty dict) — no augmentation, not even the default horizontal
              flip. The training resize still follows ``multi_scale`` and ``scale_jitter``, so the default
              ``scale_jitter=True`` still random-crops some samples.
            * non-empty dict — pass to the optional Albumentations backend;
              requires ``rfdetr[augment]`` to be installed.

            Note:
                ``aug_config`` has no effect on ``"val"``, ``"test"``, or ``"val_speed"``
                splits — augmentation is never applied outside of training.
        scale_jitter: If ``True`` (default), the training resize pipeline randomly picks between
            a direct resize (Option A) and a resize → crop → resize sequence (Option B) for scale
            variation.  Set to ``False`` to use Option A only — no random crop, annotations near
            image borders stay intact.
        gpu_postprocess: When ``True``, skip CPU augmentation and
            ``Normalize`` from the CPU pipeline.  The ``RFDETRDataModule`` then applies both augmentation and
            normalization on the GPU in ``on_after_batch_transfer`` — except the geometric ``aug_config`` entries
            (rotation, shear, perspective, ``translate_px``) and the entries listed before them, which run on the CPU
            before the resize instead, since applying them on the GPU after the square resize would produce shapes no
            camera produces (roboflow/rf-detr#1769). Those entries run through Kornia on the CPU. The exception is an
            ``Affine`` that sets ``translate_px`` with options Kornia cannot express, which runs in a strict
            Albumentations wrapper.
            Has no effect on val/test splits.
        keypoint_flip_pairs: Keypoint left/right swap pairs, or ``None`` for a
            detection-only pipeline.  On the torchvision-native default backend
            (``aug_config=None``), an empty list disables ``RandomHorizontalFlip``
            entirely instead of applying it without relabelling — mirroring
            ``AlbumentationsWrapper.from_config``'s existing gating for the same
            sentinel.
        uint8_transfer: Keep byte-valued training images in uint8 until device transfer. Applies to the ``"train"``
            split only: the pixels of a ``uint8`` image stay unnormalized here and the ``RFDETRDataModule`` normalizes
            them later, normally in its ``transfer_batch_to_device`` hook, while the targets are still normalized here.
            An image that is not ``uint8`` is still normalized on the CPU. With ``gpu_postprocess=True`` nothing is
            normalized here, and ``on_after_batch_transfer`` normalizes instead.

    Returns:
        A transform pipeline ready to be passed to :class:`CocoDetection`.

        .. note::
            This pipeline does **not** guarantee that output ``H`` and ``W`` are divisible by ``patch_size *
            num_windows``.  Divisibility is enforced at the batch level by the DataLoader collate function.  If you
            apply these transforms outside of :class:`~rfdetr.training.module_data.RFDETRDataModule`,
            pass the result
            through :func:`~rfdetr.utilities.tensors.nested_tensor_from_tensor_list` with ``block_size=patch_size *
            num_windows``, or use :func:`~rfdetr.utilities.tensors.make_collate_fn` with that value.

    Raises:
        ValueError: If ``image_set`` is not one of the recognised split names.
    """
    scales: Sequence[_Resolution] = [resolution]
    if multi_scale:
        # scales = [448, 512, 576, 640, 704, 768, 832, 896]
        scales = compute_multi_scale_scales(resolution, expanded_scales, patch_size, num_windows)
        if skip_random_resize:
            scales = [scales[-1]]
        logger.info(f"Using multi-scale training with scales: {scales}")

    if image_set not in ("train", "val", "test", "val_speed"):
        raise ValueError(f"unknown {image_set}")

    return _route_transforms(
        image_set,
        resolution,
        scales,
        square=False,
        aug_config=aug_config,
        scale_jitter=scale_jitter,
        gpu_postprocess=gpu_postprocess,
        uint8_transfer=uint8_transfer,
        keypoint_flip_pairs=keypoint_flip_pairs,
    )


def make_coco_transforms_square_div_64(
    image_set: str,
    resolution: _Resolution,
    multi_scale: bool = False,
    expanded_scales: bool = False,
    skip_random_resize: bool = False,
    patch_size: int = 16,
    num_windows: int = 4,
    aug_config: dict[str, dict[str, Any]] | None = None,
    scale_jitter: bool = True,
    gpu_postprocess: bool = False,
    keypoint_flip_pairs: list[int] | None = None,
    uint8_transfer: bool = False,
) -> Compose:
    """Create COCO transforms that resize images without preserving the aspect ratio.

    Fixed-scale training and evaluation use the configured side length or ``(height, width)`` without rounding.
    Multi-scale training samples sizes in multiples of ``patch_size * num_windows`` (64 pixels by default) or uses
    the largest candidate when ``skip_random_resize=True``. Training also supports optional random cropping.
    With ``gpu_postprocess=False``, non-empty training ``aug_config`` values use Albumentations.
    With ``gpu_postprocess=True``, torchvision handles resizing and the CPU pipeline runs the configured geometry
    that must precede resizing. The Kornia training pipeline applies the remaining augmentation and normalization
    on the device in ``on_after_batch_transfer``.

    Args:
        image_set: Dataset split identifier. Expected values are "train", "val",
            "test", or "val_speed". Each split uses a slightly different transform pipeline suited for training or
            evaluation.
        resolution: Base resolution (in pixels) to which images are resized: a side length for a square output, or
            ``(height, width)``.
        multi_scale: If True, enable multi-scale training by sampling from a set of
            resolutions (side lengths, or ``(height, width)`` pairs for a pair) instead of a single fixed size.
        expanded_scales: If True, expand the range of scales used during
            multi-scale training. Passed through to ``compute_multi_scale_scales``.
        skip_random_resize: If True and ``multi_scale`` is enabled, use only the
            largest scale returned by ``compute_multi_scale_scales`` and skip
            random selection among multiple scales.
        patch_size: Patch size used by ``compute_multi_scale_scales`` when
            determining valid resolutions (typically related to the model's patch embedding or stride).
        num_windows: Number of windows used by ``compute_multi_scale_scales`` to
            derive the list of candidate resolutions.
        aug_config: ``None`` for the default augmentation of the active backend, ``{}`` to disable configured
            transforms and default flips, or a non-empty config routed by ``gpu_postprocess``. The training
            resize still follows ``multi_scale`` and ``scale_jitter``. The default torchvision flip also
            depends on ``keypoint_flip_pairs`` (see below).

            Note:
                ``aug_config`` has no effect on ``"val"``, ``"test"``, or ``"val_speed"``
                splits — augmentation is never applied outside of training.
        scale_jitter: If ``True`` (default), the training resize pipeline randomly picks between
            a direct resize (Option A) and a resize → crop → resize sequence (Option B) for scale
            variation.  Set to ``False`` to use Option A only — no random crop, annotations near
            image borders stay intact.
        gpu_postprocess: When ``True``, skip augmentation and ``Normalize`` in the CPU pipeline.  The
            ``RFDETRDataModule`` then applies both augmentation and
            normalization on the GPU in ``on_after_batch_transfer`` — except the geometric ``aug_config`` entries
            (rotation, shear, perspective, ``translate_px``) and the entries listed before them, which run on the CPU
            before the resize instead, since applying them on the GPU after the square resize would produce shapes no
            camera produces (roboflow/rf-detr#1769). Those entries run through Kornia on the CPU. The exception is an
            ``Affine`` that sets ``translate_px`` with options Kornia cannot express, which runs in a strict
            Albumentations wrapper.
            Has no effect on val/test splits.
        keypoint_flip_pairs: Keypoint left/right swap pairs, or ``None`` for a
            detection-only pipeline.  On the torchvision-native default backend
            (``aug_config=None``), an empty list disables ``RandomHorizontalFlip``
            entirely instead of applying it without relabelling — mirroring
            ``AlbumentationsWrapper.from_config``'s existing gating for the same
            sentinel.
        uint8_transfer: Keep byte-valued training images in uint8 until device transfer. Applies to the ``"train"``
            split only: the pixels of a ``uint8`` image stay unnormalized here and the ``RFDETRDataModule`` normalizes
            them later, normally in its ``transfer_batch_to_device`` hook, while the targets are still normalized here.
            An image that is not ``uint8`` is still normalized on the CPU. With ``gpu_postprocess=True`` nothing is
            normalized here, and ``on_after_batch_transfer`` normalizes instead.

    Returns:
        A ``Compose`` object containing the composed image transforms appropriate for the specified ``image_set``.
    """
    scales: Sequence[_Resolution] = [resolution]
    if multi_scale:
        # scales = [448, 512, 576, 640, 704, 768, 832, 896]
        scales = compute_multi_scale_scales(resolution, expanded_scales, patch_size, num_windows)
        if skip_random_resize:
            scales = [scales[-1]]
        logger.info(f"Using multi-scale training with square resize and scales: {scales}")

    if image_set not in ("train", "val", "test", "val_speed"):
        raise ValueError(f"unknown {image_set}")

    return _route_transforms(
        image_set,
        resolution,
        scales,
        square=True,
        aug_config=aug_config,
        scale_jitter=scale_jitter,
        gpu_postprocess=gpu_postprocess,
        uint8_transfer=uint8_transfer,
        keypoint_flip_pairs=keypoint_flip_pairs,
    )
