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
"""Transforms and data augmentation for both image + bbox."""

from __future__ import annotations

import inspect
import random
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from functools import cache, partial
from threading import RLock
from typing import Any

try:
    import albumentations as alb
except ImportError:
    alb = None
import numpy as np
import PIL
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.utils.data import get_worker_info
from torchvision.transforms import Normalize as _TVNormalize

from rfdetr.datasets._aug_utils import (
    CONTAINER_TRANSFORM_NAMES,
    D4_ALIAS_NAMES,
    HFLIP_TRANSFORM_NAMES,
    HORIZONTAL_FLIP_ALIAS_NAMES,
    IMAGE_LEVEL_TARGET_FIELDS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    cycle_channel_stats,
    filter_keypoint_hflip_augmentations,
)
from rfdetr.utilities.box_ops import box_xyxy_to_cxcywh
from rfdetr.utilities.logger import get_logger

logger = get_logger()

# These examples build Albumentations transforms, an optional dependency (``rfdetr[augment]``).
__doctest_requires__ = {
    (
        "__getattr__",
        "_is_geometric_transform",
        "_build_albu_transform",
        "AlbumentationsWrapper",
        "AlbumentationsWrapper.__call__",
        "AlbumentationsWrapper._apply_geometric_transform",
        "AlbumentationsWrapper._image_from_output",
        "AlbumentationsWrapper.from_config",
    ): ["albumentations"]
}


class Normalize:
    def __init__(self, mean: tuple[float, ...] = IMAGENET_MEAN, std: tuple[float, ...] = IMAGENET_STD) -> None:
        self._mean = tuple(mean)
        self._std = tuple(std)
        self._normalize = _TVNormalize(mean, std)
        # Normalizers for other channel counts, built on first use.
        self._cycled: dict[int, _TVNormalize] = {}

    def __call__(self, image: Tensor, target: dict[str, Any] | None = None) -> tuple[Tensor, dict[str, Any] | None]:
        """Normalize image and convert target coordinates to relative format.

        Applies ImageNet-style channel normalization to the image, then converts
        bounding boxes from absolute xyxy pixel coordinates to normalized cxcywh
        format (divided by ``[w, h, w, h]``) and scales keypoint x/y by image
        width/height respectively.  An image with another channel count than
        the configured statistics reuses them in order, so a fourth channel is
        normalized with the first mean and standard deviation.

        Args:
            image: CHW float tensor to normalize.
            target: Optional dict with keys ``"boxes"`` (xyxy pixel coords,
                shape ``[N, 4]``) and/or ``"keypoints"`` (shape ``[N, K, 3]``
                where the third channel is visibility). Mutated copy returned;
                original is not modified.

        Returns:
            Tuple of ``(normalized_image, target)`` where ``target`` has boxes
            in normalized cxcywh format and keypoints scaled to ``[0, 1]``, or
            ``(normalized_image, None)`` when ``target`` is ``None``.

        Examples:
            >>> import torch
            >>> normalize = Normalize()
            >>> img = torch.zeros(3, 64, 64)
            >>> out_img, out_tgt = normalize(img, None)
            >>> out_tgt is None
            True
            >>> normalize(torch.zeros(4, 64, 64), None)[0].shape
            torch.Size([4, 64, 64])
        """
        normalize = self._normalize
        channels = image.shape[-3]
        if channels != len(self._mean):
            if channels not in self._cycled:
                self._cycled[channels] = _TVNormalize(
                    cycle_channel_stats(self._mean, channels), cycle_channel_stats(self._std, channels)
                )
            normalize = self._cycled[channels]
        return normalize(image), self.targets(image, target)

    @staticmethod
    def targets(image: Tensor, target: dict[str, Any] | None) -> dict[str, Any] | None:
        """Normalize boxes and keypoints using the unpadded image dimensions.

        Args:
            image: Image tensor with height and width in its final two dimensions.
            target: Annotations in pixel coordinates.

        Returns:
            A copy with boxes converted from xyxy pixels to normalized cxcywh and keypoint x/y divided by image width
            and height, or ``None`` if no annotations were supplied.

        Examples:
            >>> boxes = {"boxes": torch.tensor([[0.0, 0.0, 4.0, 2.0]])}
            >>> Normalize.targets(torch.zeros(1, 2, 4), boxes)["boxes"].tolist()
            [[0.5, 0.5, 1.0, 1.0]]
        """
        if target is None:
            return None
        target = target.copy()
        h, w = image.shape[-2:]
        if "boxes" in target:
            boxes = target["boxes"]
            boxes = box_xyxy_to_cxcywh(boxes)
            boxes = boxes / torch.tensor([w, h, w, h], dtype=torch.float32)
            target["boxes"] = boxes
        if "keypoints" in target:
            keypoints = target["keypoints"]  # shape: (N, K, 3) — x, y, visibility
            # Integer coordinates would truncate on assignment. Both calls return a copy of the caller's tensor.
            keypoints = keypoints.clone() if keypoints.is_floating_point() else keypoints.float()
            keypoints[..., 0] = keypoints[..., 0] / w
            keypoints[..., 1] = keypoints[..., 1] / h
            target["keypoints"] = keypoints
        return target


# Albumentations wrapper for RF-DETR

# Geometric transforms that affect bounding boxes
# These transforms modify spatial coordinates, so bounding boxes must be transformed accordingly.
# For custom geometric transforms, add the class name to this set.
GEOMETRIC_TRANSFORMS = {
    # Flips and transpositions not covered by HFLIP_TRANSFORM_NAMES
    "VerticalFlip",
    "Transpose",
    # Rotations and affine transforms
    "Rotate",
    "RandomRotate90",
    "Affine",
    "ShiftScaleRotate",
    "SafeRotate",
    # Crops
    "RandomCrop",
    "RandomSizedCrop",
    "AspectRandomSizedCrop",
    "CenterCrop",
    "Crop",
    "CropNonEmptyMaskIfExists",
    "RandomCropNearBBox",
    "RandomCropFromBorders",
    "RandomSizedBBoxSafeCrop",
    "BBoxSafeRandomCrop",
    "AtLeastOneBBoxRandomCrop",
    "RandomResizedCrop",
    "CropAndPad",
    # Perspective and distortions
    "Perspective",
    "ElasticTransform",
    "GridDistortion",
    "GridElasticDeform",
    "OpticalDistortion",
    "PiecewiseAffine",
    "ThinPlateSpline",
    "RandomGridShuffle",
    # Resize operations
    "Resize",
    "SmallestMaxSize",
    "LongestMaxSize",
    "CappedLongestMaxSize",
    "RandomScale",
    "Downscale",
    # Padding and symmetry
    "PadIfNeeded",
    "Pad",
} | HFLIP_TRANSFORM_NAMES

#: Transforms whose keypoints use the continuous image origin rather than pixel-index coordinates.
_ORIGIN_KEYPOINT_TRANSFORMS = frozenset(
    {
        "Resize",
        "SmallestMaxSize",
        "LongestMaxSize",
        "CappedLongestMaxSize",
        "RandomScale",
        "RandomSizedCrop",
        "AspectRandomSizedCrop",
        "RandomResizedCrop",
        "RandomSizedBBoxSafeCrop",
        "CropAndPad",
        "RandomGridShuffle",
    }
)

#: Transforms that resize masks with ``cv2.resize``. The Albumentations default for masks, ``cv2.INTER_NEAREST``, takes
#: the top-left corner of each output pixel. Center sampling aligns masks with the default image resize.
_MASK_RESIZE_TRANSFORMS = frozenset(
    {
        "Resize",
        "SmallestMaxSize",
        "LongestMaxSize",
        "CappedLongestMaxSize",
        "RandomScale",
        "RandomSizedCrop",
        "AspectRandomSizedCrop",
        "RandomResizedCrop",
        "RandomSizedBBoxSafeCrop",
        "CropAndPad",
    }
)

#: ``cv2.INTER_NEAREST_EXACT``, which samples the center of each output pixel.
_INTER_NEAREST = 0
_INTER_NEAREST_EXACT = 6

#: Serialize temporary target dispatch changes across wrappers that share transform instances.
_ALBU_KEYPOINT_LOCK = RLock()

# Albumentations container/meta transforms that hold nested transforms
ALBUMENTATIONS_CONTAINERS = frozenset({"OneOf", "SomeOf", "Sequential"})

# Config name for the conditional-cap resize transform built by _capped_longest_max_size_cls().
_CAPPED_LONGEST_MAX_SIZE_NAME = "CappedLongestMaxSize"

# Config name for the aspect-keeping crop built by _aspect_random_sized_crop_cls().
_ASPECT_RANDOM_SIZED_CROP_NAME = "AspectRandomSizedCrop"


@cache
def _capped_longest_max_size_cls() -> type:
    """Build a ``LongestMaxSize`` subclass that only shrinks, never upscales.

    Standard ``alb.LongestMaxSize`` always forces the longest side to exactly ``max_size``, scaling the image up
    when its current longest side is smaller than the target. Chained after ``SmallestMaxSize`` (as in RF-DETR's
    non-square training resize), this silently inflates every image whose aspect ratio keeps the long side below
    ``max_size`` — the common case, since ``max_size`` defaults to the DETR-style 1333 cap while typical training
    resolutions are far smaller.

    This subclass clamps the resolved scale factor to ``<= 1.0``, giving it torchvision
    ``RandomResize``-style conditional-cap semantics: a no-op when the image already fits within ``max_size``, a
    shrink when it doesn't. Lazily defined (not at module scope) so importing this module never requires
    Albumentations to be installed. The class is also this module's ``CappedLongestMaxSize`` attribute (see
    :func:`__getattr__`), so it pickles into DataLoader workers started with ``spawn`` or ``forkserver``.

    Returns:
        A ``LongestMaxSize`` subclass with capped (never-upscale) resize behaviour.
    """

    class CappedLongestMaxSize(alb.LongestMaxSize):  # type: ignore[misc]
        # Pickle looks the class up by its module and this name. Set before Albumentations registers the class.
        __qualname__ = _CAPPED_LONGEST_MAX_SIZE_NAME

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            resolved: dict[str, Any] = super().get_params_dependent_on_data(params, data)
            resolved["scale"] = min(resolved["scale"], 1.0)
            return resolved

    return CappedLongestMaxSize


@cache
def _aspect_random_sized_crop_cls() -> type:
    """Build a ``RandomSizedCrop`` subclass whose crop keeps its aspect ratio when it does not fit the image.

    Standard ``alb.RandomSizedCrop`` samples the crop height, derives the width from ``w2h_ratio`` and then clips each
    side to the image on its own, so a crop wider or taller than the image takes another aspect ratio and the resize to
    ``size`` stretches it. This subclass shrinks both sides by one factor instead, as
    :class:`rfdetr.datasets._torchvision.RandomSizedCrop` does. A crop that fits the image keeps the standard crop box
    and random draws. Lazily defined (not at module scope) so importing this module never requires Albumentations to
    be installed. The class is also this module's ``AspectRandomSizedCrop`` attribute (see :func:`__getattr__`), so it
    pickles into DataLoader workers started with ``spawn`` or ``forkserver``.

    Returns:
        A ``RandomSizedCrop`` subclass that keeps the crop's aspect ratio.
    """

    class AspectRandomSizedCrop(alb.RandomSizedCrop):  # type: ignore[misc]
        """``RandomSizedCrop`` that shrinks both crop sides by one factor to fit the image."""

        # Pickle looks the class up by its module and this name. Set before Albumentations registers the class.
        __qualname__ = _ASPECT_RANDOM_SIZED_CROP_NAME

        def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
            image_height, image_width = params["shape"][:2]
            crop_height = self.py_random.randint(*self.min_max_height)
            crop_width = max(1, int(crop_height * self.w2h_ratio))
            fit = min(1.0, image_height / crop_height, image_width / crop_width)
            if fit < 1.0:
                crop_height = min(image_height, max(1, round(crop_height * fit)))
                crop_width = min(image_width, max(1, round(crop_width * fit)))
            h_start = self.py_random.random()
            w_start = self.py_random.random()
            y_min = int((image_height - crop_height + 1) * h_start)
            x_min = int((image_width - crop_width + 1) * w_start)
            return {"crop_coords": (x_min, y_min, x_min + crop_width, y_min + crop_height)}

    return AspectRandomSizedCrop


# Config names of the RF-DETR transform classes, each built on first use by its factory.
_CUSTOM_TRANSFORM_FACTORIES: dict[str, Callable[[], type]] = {
    _CAPPED_LONGEST_MAX_SIZE_NAME: _capped_longest_max_size_cls,
    _ASPECT_RANDOM_SIZED_CROP_NAME: _aspect_random_sized_crop_cls,
}


def __getattr__(name: str) -> type:
    """Return an RF-DETR Albumentations transform class by its module-level name, building it on first access.

    The classes subclass optional Albumentations transforms, so they are built by their factories rather than at
    import. Pickle finds a class by its module and name, and a DataLoader worker started with ``spawn`` or
    ``forkserver`` resolves the classes through this hook.

    Args:
        name: Attribute requested from this module.

    Returns:
        The transform class built for ``name``.

    Raises:
        AttributeError: If ``name`` is not an RF-DETR transform class, or Albumentations is not installed.

    Examples:
        >>> import pickle
        >>> resize = _build_albu_transform("CappedLongestMaxSize", {"max_size": 64})
        >>> type(pickle.loads(pickle.dumps(resize))) is type(resize)
        True
    """
    factory = _CUSTOM_TRANSFORM_FACTORIES.get(name)
    if factory is None or alb is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return factory()


def _is_geometric_transform(transform: alb.BasicTransform) -> bool:
    """Return True if transform (or any nested transform) affects spatial coordinates.

    For container transforms such as ``A.OneOf`` or ``A.Sequential``, returns ``True`` when *any* nested transform is
    geometric so that bounding-box handling is enabled for the whole container.

    Args:
        transform: Albumentations transform to inspect.

    Returns:
        ``True`` if the transform modifies spatial layout; ``False`` otherwise.

    Examples:
        >>> from albumentations import GaussianBlur, HorizontalFlip, OneOf
        >>> _is_geometric_transform(HorizontalFlip())
        True
        >>> _is_geometric_transform(GaussianBlur())
        False
        >>> _is_geometric_transform(OneOf([HorizontalFlip(), GaussianBlur()]))
        True
    """
    if type(transform).__name__ in GEOMETRIC_TRANSFORMS:
        return True
    # Recursively check nested transforms in container transforms
    if hasattr(transform, "transforms"):
        return any(_is_geometric_transform(t) for t in transform.transforms)
    return False


def _apply_in_pixel_coordinates(
    keypoints: NDArray[Any], *, apply: Callable[..., NDArray[Any]], **params: Any
) -> NDArray[Any]:
    """Apply one Albumentations transform in its pixel-index coordinate frame."""
    if keypoints.size == 0:
        return apply(keypoints, **params)
    shifted = keypoints.copy()
    shifted[:, :2] -= 0.5
    transformed = apply(shifted, **params)
    transformed[:, :2] += 0.5
    return transformed


@contextmanager
def _align_albu_keypoint_transforms(transform: alb.BasicTransform) -> Iterator[None]:
    """Adapt executed geometric leaves and restore the caller's transforms after the batch."""
    adapted: list[tuple[dict[str, Any], Callable[..., Any]]] = []

    def adapt(node: alb.BasicTransform) -> None:
        children = getattr(node, "transforms", None)
        if children is not None:
            for child in children:
                adapt(child)
        elif type(node).__name__ in GEOMETRIC_TRANSFORMS - _ORIGIN_KEYPOINT_TRANSFORMS:
            targets = node._key2func
            if "keypoints" in targets and not any(targets is prior for prior, _ in adapted):
                original = targets["keypoints"]
                adapted.append((targets, original))
                targets["keypoints"] = partial(_apply_in_pixel_coordinates, apply=original)

    with _ALBU_KEYPOINT_LOCK:
        try:
            adapt(transform)
            yield
        finally:
            for targets, original in adapted:
                targets["keypoints"] = original


def _build_albu_transform(name: str, params: dict[str, Any]) -> alb.BasicTransform:
    """Build a single Albumentations transform from its name and parameter dict.

    Handles container transforms (``OneOf``, ``SomeOf``, ``Sequential``) by recursively building the nested
    ``transforms`` list.  Leaf transforms are instantiated directly from the ``albumentations`` namespace.

    For ``OneOf`` and ``Sequential``, the container-level ``p`` is respected when
    explicitly provided. When omitted, RF-DETR defaults it to ``1.0`` to preserve
    existing behavior. For ``OneOf``, which child is applied (when the container fires)
    is determined by the children's own ``p`` values; at least one nested transform is required.
    ``Sequential`` runs all transforms in order when the container fires.

    Args:
        name: Transform name (e.g. ``"HorizontalFlip"``, ``"OneOf"``).
        params: Parameter dictionary for the transform.  For container transforms
            the dict must contain a ``"transforms"`` key whose value is a list of single-key dicts ``{name: params}``.

    Returns:
        Instantiated Albumentations transform.

    Raises:
        ImportError: If Albumentations is not installed.
        ValueError: If ``name`` is unknown or ``params`` is malformed.

    Examples:
        >>> from albumentations import HorizontalFlip, OneOf
        >>> t = _build_albu_transform("HorizontalFlip", {"p": 0.5})
        >>> isinstance(t, HorizontalFlip)
        True
        >>> container = _build_albu_transform(
        ...     "OneOf",
        ...     {"transforms": [{"HorizontalFlip": {"p": 1.0}}, {"VerticalFlip": {"p": 1.0}}]},
        ... )
        >>> isinstance(container, OneOf)
        True
    """
    if alb is None:
        raise ImportError(
            "Custom Albumentations augmentations require the optional augmentation extra. "
            "Install with: pip install 'rfdetr[augment]'"
        )

    if name in ALBUMENTATIONS_CONTAINERS:
        raw_nested = params.get("transforms", [])
        if not isinstance(raw_nested, list):
            raise ValueError(f"'{name}.transforms' must be a list, got {type(raw_nested).__name__}")
        nested_transforms: list[alb.BasicTransform] = []
        for entry in raw_nested:
            if not isinstance(entry, dict) or len(entry) != 1:
                raise ValueError(f"Each nested transform entry must be a single-key dict, got {entry!r}")
            nested_name, nested_params = next(iter(entry.items()))
            if not isinstance(nested_params, dict):
                raise ValueError(
                    f"Parameters for nested transform '{nested_name}' must be a dict, "
                    f"got {type(nested_params).__name__}"
                )
            nested_transforms.append(_build_albu_transform(nested_name, nested_params))

        if name == "OneOf":
            if not nested_transforms:
                raise ValueError("'OneOf' requires at least one transform")
            other_params = {k: v for k, v in params.items() if k != "transforms"}
            other_params.setdefault("p", 1.0)
        elif name == "Sequential":
            other_params = {k: v for k, v in params.items() if k != "transforms"}
            other_params.setdefault("p", 1.0)
        else:
            other_params = {k: v for k, v in params.items() if k != "transforms"}

        container_cls = getattr(alb, name, None)
        if container_cls is None:
            raise ValueError(f"Unknown Albumentations container: {name!r}")
        return container_cls(transforms=nested_transforms, **other_params)

    factory = _CUSTOM_TRANSFORM_FACTORIES.get(name)
    aug_cls = factory() if factory is not None else getattr(alb, name, None)
    if aug_cls is None:
        raise ValueError(f"Unknown Albumentations transform: {name!r}")
    albu_params = _normalize_albu_params(name, params, aug_cls)
    if name in _MASK_RESIZE_TRANSFORMS and "mask_interpolation" in inspect.signature(aug_cls).parameters:
        # Match an explicitly nearest-neighbor image resize. An explicit mask setting still takes precedence.
        mask_default = _INTER_NEAREST if albu_params.get("interpolation") == _INTER_NEAREST else _INTER_NEAREST_EXACT
        albu_params.setdefault("mask_interpolation", mask_default)
    return aug_cls(**albu_params)


@cache
def _random_sized_crop_uses_size_param(aug_cls: type) -> bool:
    """Return whether ``RandomSizedCrop`` expects a ``size`` keyword.

    The Albumentations 2.x API changed ``RandomSizedCrop`` from separate ``height``/``width`` parameters to a single
    ``size=(height, width)`` parameter. This helper caches the signature check per class so repeated transform
    construction during dataset setup does not repeat introspection.

    Args:
        aug_cls: Albumentations transform class to inspect.

    Returns:
        ``True`` when the class accepts a ``size`` keyword argument; otherwise ``False``.
    """
    signature = inspect.signature(aug_cls)
    return "size" in signature.parameters


def _normalize_albu_params(name: str, params: dict[str, Any], aug_cls: type) -> dict[str, Any]:
    """Normalize transform params across Albumentations API variations.

    Currently this adapts ``RandomSizedCrop`` and ``AspectRandomSizedCrop`` arguments so a config using
    ``height``/``width`` works on Albumentations 2.x and a config using ``size=(height, width)`` still works on
    Albumentations 1.x.

    Args:
        name: Albumentations transform name.
        params: Raw transform parameter mapping from config.
        aug_cls: Albumentations transform class that will be instantiated.

    Returns:
        A normalized copy of ``params`` suitable for the installed Albumentations version.

    Examples:
        >>> class CropV2:
        ...     def __init__(self, *, size, min_max_height): ...
        >>> _normalize_albu_params(
        ...     "RandomSizedCrop",
        ...     {"min_max_height": [384, 600], "height": 640, "width": 640},
        ...     CropV2,
        ... )
        {'min_max_height': [384, 600], 'size': (640, 640)}
    """
    normalized_params = dict(params)
    if name not in {"RandomSizedCrop", _ASPECT_RANDOM_SIZED_CROP_NAME}:
        return normalized_params

    uses_size = _random_sized_crop_uses_size_param(aug_cls)

    if uses_size:
        # Albumentations 2.x-style API: expects ``size`` and does not accept
        # separate ``height``/``width`` kwargs.
        has_size = "size" in normalized_params
        has_height = "height" in normalized_params
        has_width = "width" in normalized_params

        if has_size:
            # When ``size`` is already provided, drop any legacy ``height``/``width``
            # so they are never forwarded as unexpected keyword arguments.
            normalized_params.pop("height", None)
            normalized_params.pop("width", None)
            return normalized_params

        if has_height and has_width:
            height = normalized_params.pop("height")
            width = normalized_params.pop("width")
            normalized_params["size"] = (height, width)
            return normalized_params

        if has_height != has_width:
            # One of ``height``/``width`` was provided without the other and no
            # explicit ``size`` was given. This is ambiguous for the
            # Albumentations 2.x API, so raise a targeted error instead of
            # silently dropping parameters and surfacing a generic
            # "missing required argument 'size'" error later.
            missing = "width" if has_height and not has_width else "height"
            raise ValueError(
                f"RandomSizedCrop for the installed Albumentations version expects "
                f"'size=(height, width)'. Received only one of 'height'/'width' "
                f"without 'size' (missing '{missing}')."
            )

        # No ``size``, ``height``, or ``width`` provided; let Albumentations
        # surface its own error about missing required arguments.
        return normalized_params

    # NOTE: For Albumentations builds >=1.4.24, ``RandomSizedCrop`` typically
    # uses a ``size`` argument and ``uses_size`` will be True. This project
    # also supports Albumentations 1.x-style APIs (and synthetic v1-style
    # classes used in tests) where ``RandomSizedCrop`` may not accept ``size``
    # directly; in those cases we map a provided ``size`` tuple back to
    # separate ``height``/``width`` kwargs for compatibility.
    if not uses_size and "size" in normalized_params:  # v1-style API compatibility path
        size = normalized_params.get("size")
        if isinstance(size, Sequence) and len(size) == 2:
            normalized_params.setdefault("height", size[0])
            normalized_params.setdefault("width", size[1])
            # Only remove ``size`` after a successful conversion; otherwise leave
            # it so Albumentations can raise an appropriate error.
            normalized_params.pop("size", None)

    return normalized_params


def _image_channels(image: NDArray[Any]) -> int:
    """Return the channel count of an image array, counting a 2-D grayscale array as one channel.

    Args:
        image: ``(H, W)`` grayscale or ``(H, W, C)`` image array.

    Returns:
        Number of channels of *image*.

    Examples:
        >>> _image_channels(np.zeros((8, 10), dtype=np.uint8))
        1
        >>> _image_channels(np.zeros((8, 10, 4), dtype=np.uint8))
        4
    """
    return 1 if image.ndim == 2 else int(image.shape[-1])


class AlbumentationsWrapper:
    """Wrapper to apply Albumentations transforms to (image, target) tuples.

    This wrapper integrates Albumentations transforms with RF-DETR's data pipeline, automatically handling bounding box
    and segmentation mask transformations for geometric augmentations while preserving the (image, target) tuple format.

    The wrapper automatically detects transform types:
    - **Geometric transforms** (flips, rotations, crops): Bounding boxes and instance
      masks are transformed along with the image to maintain correct object localization.
    - **Pixel-level transforms** (blur, color adjustments, noise): Bounding boxes and
      masks remain unchanged as only pixel values are modified.

    Detection checks the transform class name against ``GEOMETRIC_TRANSFORMS`` and recursively inspects nested container
    transforms (for example ``OneOf`` and ``Sequential``). For geometric transforms, bbox_params are automatically
    configured to handle coordinate transformations, clip boxes to image boundaries, and remove invalid boxes.

    Note:
        When masks are present, a geometric transform re-derives each box from its transformed mask (exclusive end,
        pixel-snapped) and drops instances whose non-empty mask became empty. Box-only instances (empty input mask)
        keep the Albumentations box.

    Args:
        transform: Albumentations transform to apply (e.g., alb.HorizontalFlip, alb.GaussianBlur).
        keypoint_flip_pairs: Joint index pairs for left/right swapping after a horizontal flip.
            ``None`` (default) means a detection pipeline -- no keypoint handling.
            An empty list ``[]`` marks a keypoint pipeline without semantic flip
            pairs, so horizontal-flip transforms should have been stripped from
            config before this point.

    Examples:
        >>> from albumentations import GaussianBlur, HorizontalFlip
        >>> # Geometric transform - automatically transforms boxes
        >>> wrapper = AlbumentationsWrapper(HorizontalFlip(p=1.0))
        >>> image = Image.new("RGB", (300, 400))
        >>> target = {"boxes": torch.tensor([[10, 20, 100, 200]]), "labels": torch.tensor([1])}
        >>> aug_image, aug_target = wrapper(image, target)

        >>> # Pixel-level transform - automatically preserves boxes
        >>> wrapper = AlbumentationsWrapper(GaussianBlur(p=1.0))
        >>> aug_image, aug_target = wrapper(image, target)

    Note:
        For custom geometric transforms, add the transform class name to the GEOMETRIC_TRANSFORMS set at module level.

    Raises:
        ImportError: If Albumentations is not installed.
    """

    def __init__(self, transform: alb.BasicTransform, keypoint_flip_pairs: list[int] | None = None) -> None:
        if alb is None:
            raise ImportError(
                "Custom Albumentations augmentations require the optional augmentation extra. "
                "Install with: pip install 'rfdetr[augment]'"
            )

        # Named in the error raised when the transform changes the channel count of the image.
        self._transform_name = type(transform).__name__
        # Auto-detect if transform is geometric (recursively for containers)
        self._is_geometric = _is_geometric_transform(transform)
        self._keypoint_flip_pairs = list(keypoint_flip_pairs or [])
        self._uses_execution_log = False
        self._worker_seed: int | None = None

        if self._is_geometric:
            # Wrap geometric transform with bbox handling capabilities
            # bbox_params configure how Albumentations should transform bounding boxes:
            needs_swap = bool(self._keypoint_flip_pairs)
            # Log entries exist only because Albumentations' update_params_shape injects a
            # "shape" key into params; a param-less custom transform without that injection
            # would silently drop out of parity tracking.
            self._uses_execution_log = needs_swap and self._records_each_applied_transform(transform)
            if self._uses_execution_log:
                # ReplayCompose deep-copies params per step; pointless once the log decides the swap.
                compose_cls = alb.Compose
            elif needs_swap and hasattr(alb, "ReplayCompose"):
                compose_cls = alb.ReplayCompose
            else:
                if needs_swap:
                    logger.warning(
                        "albumentations.ReplayCompose not available; horizontal-flip keypoint "
                        "slot swapping is disabled. Upgrade albumentations to >=1.3."
                    )
                compose_cls = alb.Compose
            self.transform = compose_cls(
                [transform],
                bbox_params=alb.BboxParams(
                    format="pascal_voc",  # Boxes are in (x1, y1, x2, y2) format
                    label_fields=["category_ids", "idxs"],  # Track labels and indices for per-instance field sync
                    min_visibility=0.0,  # Remove boxes with zero visibility/area after transformation
                    clip=True,  # Clip box coordinates to image boundaries after transformation
                ),
                keypoint_params=alb.KeypointParams(
                    format="xy",
                    label_fields=["keypoint_instance_ids", "keypoint_point_ids", "keypoint_visibility"],
                    remove_invisible=False,
                ),
            )
            self.transform.save_applied_params = self._uses_execution_log
            if needs_swap and not self._uses_execution_log:
                self._warn_unlogged_repeating_container(transform)
        else:
            # Wrap non-geometric transform without bbox handling
            # Simpler composition since boxes don't need transformation
            self.transform = alb.Compose([transform])

    def _seed_in_worker(self) -> None:
        """Give this wrapper its own random stream the first time it runs in a DataLoader worker.

        Albumentations keeps random state on each transform and ignores the global seeds. Workers start with a copy of
        that state, so without this step they would all draw the same parameters. The new seed comes from the worker's
        torch generator, which makes it reproducible and different for every worker and every wrapper. The transforms of
        a container share one stream, as equal seeds would make them take the same random decisions.

        Outside a worker nothing changes.
        """
        worker = get_worker_info()
        if worker is None or worker.seed == self._worker_seed:
            return
        self._worker_seed = worker.seed
        seed = int(torch.randint(2**63 - 1, ()).item())
        self.transform.set_random_state(np.random.default_rng(seed), random.Random(seed))

    def __repr__(self) -> str:
        """Return a readable string representation of the wrapper.

        Returns:
            Representation including the wrapped transform and type.
        """
        transform = None
        if isinstance(self.transform, alb.Compose):
            for candidate in self.transform.transforms:
                if isinstance(candidate, alb.BasicTransform):
                    transform = candidate
                    break
        elif isinstance(self.transform, alb.BasicTransform):
            transform = self.transform

        if transform is None:
            return object.__repr__(self)

        transform_type = "geometric" if self._is_geometric else "pixel-level"
        return f"{self.__class__.__name__}(transform={transform}, type={transform_type})"

    def _image_from_output(self, image_in: NDArray[Any], augmented: dict[str, Any]) -> Image.Image | Tensor:
        """Restore the image type, refusing a transform that changed its channel count.

        The loaders decode every image to the model's channel count and ``Normalize`` reuses its statistics for any
        width, so a channel dropped or added here would otherwise reach the model without an error.

        Args:
            image_in: ``(H, W)`` grayscale or ``(H, W, C)`` array passed to the transform.
            augmented: Albumentations output holding the transformed ``"image"``.

        Returns:
            Transformed image as a PIL Image or a float tensor matching the input representation.

        Raises:
            ValueError: If the transformed image has another channel count than *image_in*, for example ``ToGray``
                turning a four-channel image into three channels.

        Examples:
            >>> from albumentations import HorizontalFlip
            >>> wrapper = AlbumentationsWrapper(HorizontalFlip(p=1.0))
            >>> pixels = np.zeros((8, 10, 4), dtype=np.uint8)
            >>> wrapper._image_from_output(pixels, {"image": pixels}).mode
            'RGBA'
            >>> wrapper._image_from_output(pixels, {"image": pixels[..., :3]})  # doctest: +ELLIPSIS
            Traceback (most recent call last):
            ...
            ValueError: Albumentations transform HorizontalFlip changed the image from 4 to 3 channels...
        """
        image_out = augmented["image"]
        channels_in = _image_channels(image_in)
        channels_out = _image_channels(image_out)
        if channels_out != channels_in:
            raise ValueError(
                f"Albumentations transform {self._transform_name} changed the image from {channels_in} to "
                f"{channels_out} channels, but the model takes the channel count the images were loaded with. "
                f"Remove it from aug_config or use a transform that keeps {channels_in}-channel images."
            )
        # A Kornia prefix can produce float values outside [0, 1]; preserve them across a geometric fallback.
        if np.issubdtype(image_in.dtype, np.floating):
            return torch.from_numpy(np.ascontiguousarray(image_out)).permute(2, 0, 1)
        return Image.fromarray(image_out)

    @staticmethod
    def _boxes_to_numpy(boxes: Tensor | NDArray[Any]) -> NDArray[Any]:
        """Convert boxes to numpy array and validate shape.

        >>> import torch
        >>> boxes = torch.tensor([[10.0, 20.0, 30.0, 40.0]])
        >>> AlbumentationsWrapper._boxes_to_numpy(boxes).shape
        (1, 4)
        """
        boxes_np = boxes.cpu().numpy() if torch.is_tensor(boxes) else np.array(boxes)
        if len(boxes_np.shape) != 2 or boxes_np.shape[1] != 4:
            raise ValueError(f"boxes must have shape (N, 4), got {boxes_np.shape}")
        return boxes_np

    @staticmethod
    def _keypoints_to_numpy(keypoints: Tensor | NDArray[Any], num_boxes: int) -> NDArray[Any]:
        """Convert keypoints to numpy array and validate shape.

        >>> import torch
        >>> keypoints = torch.tensor([[[10.0, 20.0, 2.0]]])
        >>> AlbumentationsWrapper._keypoints_to_numpy(keypoints, 1).shape
        (1, 1, 3)
        """
        keypoints_np = keypoints.cpu().numpy() if torch.is_tensor(keypoints) else np.array(keypoints)
        if len(keypoints_np.shape) != 3 or keypoints_np.shape[2] != 3:
            raise ValueError(f"keypoints must have shape (N, K, 3), got {keypoints_np.shape}")
        if keypoints_np.shape[0] != num_boxes:
            raise ValueError(
                f"keypoints first dimension must match number of boxes ({num_boxes}), got {keypoints_np.shape[0]}"
            )
        return keypoints_np

    @staticmethod
    def _build_albu_keypoints(keypoints_np: NDArray[Any], idxs: list[int]) -> dict[str, Any]:
        """Flatten per-instance keypoints into Albumentations keypoint fields.

        >>> keypoints = np.array([[[10.0, 20.0, 2.0], [0.0, 0.0, 0.0]]], dtype=np.float32)
        >>> fields = AlbumentationsWrapper._build_albu_keypoints(keypoints, [0])
        >>> fields["keypoints"]
        [(10.0, 20.0), (0.0, 0.0)]
        """
        albu_keypoints: list[tuple[float, float]] = []
        instance_ids: list[float] = []
        point_ids: list[float] = []
        visibility: list[float] = []
        for original_idx in idxs:
            for point_idx, point in enumerate(keypoints_np[original_idx]):
                x, y, visible = point.tolist()
                albu_keypoints.append((float(x), float(y)))
                instance_ids.append(float(original_idx))
                point_ids.append(float(point_idx))
                visibility.append(float(visible))
        return {
            "keypoints": albu_keypoints,
            "keypoint_instance_ids": instance_ids,
            "keypoint_point_ids": point_ids,
            "keypoint_visibility": visibility,
        }

    @staticmethod
    def _records_each_applied_transform(transform: alb.BasicTransform) -> bool:
        """Return whether every container records each applied child occurrence.

        Programmatic containers such as ``OneOrOther`` omit execution records, so their pipelines must retain replay-
        based flip handling.

        Args:
            transform: Albumentations transform or container to inspect.

        Returns:
            ``True`` when execution logging covers every nested transform.
        """
        return AlbumentationsWrapper._first_unlogged_container(transform) is None

    @staticmethod
    def _first_unlogged_container(transform: alb.BasicTransform) -> str | None:
        """Return the class name of the first container that disables execution logging.

        Any container type outside the exact-name allowlist -- including a subclass of an
        allowlisted class -- blocks execution logging for the whole tree.

        Args:
            transform: Albumentations transform or container to inspect.

        Returns:
            Class name of the offending container, or ``None`` when the tree is fully logged.
        """
        if not hasattr(transform, "transforms"):
            return None
        if type(transform).__name__ not in CONTAINER_TRANSFORM_NAMES | {"Compose", "ReplayCompose", "RandomOrder"}:
            return type(transform).__name__
        for child in transform.transforms:
            offender = AlbumentationsWrapper._first_unlogged_container(child)
            if offender is not None:
                return offender
        return None

    @staticmethod
    def _has_repeating_some_of(transform: alb.BasicTransform) -> bool:
        """Return whether the tree contains a ``SomeOf`` drawing the same child more than once.

        Args:
            transform: Albumentations transform or container to inspect.

        Returns:
            ``True`` when a ``SomeOf(replace=True)`` node -- or a subclass of one -- with
            ``n > 1`` is present.
        """
        # isinstance, not an exact name check: a SomeOf subclass repeats draws just the same.
        if isinstance(transform, alb.SomeOf) and getattr(transform, "replace", False):
            if int(getattr(transform, "n", 1) or 1) > 1:
                return True
        children = getattr(transform, "transforms", None)
        if not children:
            return False
        return any(AlbumentationsWrapper._has_repeating_some_of(child) for child in children)

    @staticmethod
    def _warn_unlogged_repeating_container(transform: alb.BasicTransform) -> None:
        """Warn once when replay fallback can mislabel repeated ``SomeOf(replace=True)`` draws.

        Replay metadata stores each transform once, so a child drawn twice by
        ``SomeOf(replace=True)`` collapses into a single entry and the horizontal-flip parity
        derived from it can be wrong. Only fires for keypoint pipelines, which are the only
        consumers of that parity.

        Args:
            transform: Albumentations transform or container wrapped by this instance.
        """
        if not AlbumentationsWrapper._has_repeating_some_of(transform):
            return
        offender = AlbumentationsWrapper._first_unlogged_container(transform)
        logger.warning(
            "Albumentations container %r is not recognised for execution logging, so keypoint "
            "horizontal-flip parity falls back to replay metadata. Repeated draws from "
            "SomeOf(replace=True) collapse into a single replay entry and the paired-joint swap "
            "may be applied incorrectly.",
            offender or "unknown",
        )

    @staticmethod
    def _replay_horizontal_flip_parity(replay: Any) -> bool:
        """Return whether Albumentations replay metadata applied an odd number of horizontal flips.

        Only horizontal mirrors are counted; vertical flips, transposes and non-``h`` ``D4``
        elements never toggle the keypoint-slot swap.

        Args:
            replay: ``ReplayCompose`` metadata from an Albumentations call.

        Returns:
            ``True`` only when the applied horizontal mirrors require a keypoint-slot swap.
        """
        if not isinstance(replay, dict):
            return False

        transforms = replay.get("transforms")
        if isinstance(transforms, list):
            return (
                sum(AlbumentationsWrapper._replay_horizontal_flip_parity(transform) for transform in transforms) % 2
                == 1
            )

        if not replay.get("applied", False):
            return False

        transform_name = str(replay.get("__class_fullname__", "")).rsplit(".", 1)[-1]
        if transform_name in HORIZONTAL_FLIP_ALIAS_NAMES:
            return True
        if transform_name == "Flip":
            params = replay.get("params") or {}
            return int(params.get("axis", params.get("d", -1))) == 1
        if transform_name in D4_ALIAS_NAMES:
            params = replay.get("params") or {}
            return str(params.get("group_element")) == "h"
        return False

    @staticmethod
    def _rebuild_keypoints_from_albu(
        augmented: dict[str, Any],
        kept_idxs: list[int],
        keypoints_np: NDArray[Any],
        flip_pairs: list[int] | None = None,
        did_flip: bool = False,
    ) -> Tensor:
        """Rebuild transformed keypoints and keep them synchronized with kept boxes.

        Args:
            augmented: Augmented output dict from Albumentations.
            kept_idxs: Original instance indices of surviving boxes.
            keypoints_np: Original keypoint array, shape (N_orig, K, 3).
            flip_pairs: Flat list of paired joint indices ``[a0, b0, a1, b1, ...]``
                to swap when a horizontal flip is detected.  Each consecutive pair
                ``(flip_pairs[i], flip_pairs[i+1])`` names two joints that are
                left/right mirrors of each other (e.g., left_eye, right_eye).
            did_flip: Whether a horizontal flip was applied this step.

        Returns:
            Keypoint tensor of shape ``(len(kept_idxs), K, 3)``.
        """
        num_keypoints = keypoints_np.shape[1]
        keypoints_out = np.zeros((len(kept_idxs), num_keypoints, 3), dtype=np.float32)
        kept_position_by_idx = {int(original_idx): position for position, original_idx in enumerate(kept_idxs)}
        height, width = augmented["image"].shape[:2]

        albu_kps = augmented.get("keypoints", [])
        if albu_kps:
            inst_ids = augmented.get("keypoint_instance_ids", [])
            pt_ids = augmented.get("keypoint_point_ids", [])
            visible = augmented.get("keypoint_visibility", [])
            xy = np.asarray([(float(p[0]), float(p[1])) for p in albu_kps], dtype=np.float32)
            # A point on an image edge stays visible even when float32 rounding puts it just outside.
            xy_inside = np.clip(xy, 0, [width, height])
            inside = (np.abs(xy - xy_inside) < 1e-3).all(axis=1)
            inst = np.array([kept_position_by_idx.get(int(ii), -1) for ii in inst_ids], dtype=np.intp)
            ptid = np.array([int(p) for p in pt_ids], dtype=np.intp)
            vis = np.asarray([float(v) for v in visible], dtype=np.float32)
            valid = (inst >= 0) & (ptid >= 0) & (ptid < num_keypoints) & (vis > 0) & inside
            valid_idx = np.where(valid)[0]
            if len(valid_idx) > 0:
                keypoints_out[inst[valid_idx], ptid[valid_idx], :2] = xy_inside[valid_idx]
                keypoints_out[inst[valid_idx], ptid[valid_idx], 2] = vis[valid_idx]

        result = torch.as_tensor(keypoints_out, dtype=torch.float32)

        if did_flip and flip_pairs:
            # Build permutation index and apply in a single indexed gather (O(1) dispatch vs O(K) clones)
            num_kpts = result.shape[1]
            perm = torch.arange(num_kpts)
            for i in range(0, len(flip_pairs) - 1, 2):
                ai, bi = flip_pairs[i], flip_pairs[i + 1]
                if ai < num_kpts and bi < num_kpts:
                    perm[ai] = bi
                    perm[bi] = ai
            result = result[:, perm, :]

        return result

    def _resolve_keypoint_swap(
        self, augmented: dict[str, Any], kept_idxs: list[int], keypoints_np: NDArray[Any]
    ) -> Tensor:
        """Rebuild keypoints, swapping paired joints when horizontal-flip parity is odd.

        Prefers the execution log, which records every applied child occurrence, and falls back
        to ``ReplayCompose`` metadata otherwise. The log entries are reshaped into replay-shaped
        dicts so a single parity predicate serves both sources.

        Args:
            augmented: Augmented output dict from Albumentations.
            kept_idxs: Original instance indices of surviving boxes.
            keypoints_np: Original keypoint array, shape (N_orig, K, 3).

        Returns:
            Keypoint tensor of shape ``(len(kept_idxs), K, 3)``.
        """
        replay = augmented.get("replay")
        if self._uses_execution_log and "applied_transforms" in augmented:
            replay = {
                "transforms": [
                    {"__class_fullname__": name, "params": params, "applied": True}
                    for name, params in augmented["applied_transforms"]
                ]
            }
        did_flip = self._replay_horizontal_flip_parity(replay) if self._keypoint_flip_pairs else False
        return self._rebuild_keypoints_from_albu(
            augmented,
            kept_idxs,
            keypoints_np,
            flip_pairs=self._keypoint_flip_pairs,
            did_flip=did_flip,
        )

    @staticmethod
    def _clear_per_instance_fields(target: dict[str, Any], num_boxes: int) -> dict[str, Any]:
        """Clear all per-instance fields when no boxes remain.

        >>> import torch
        >>> target = {"area": torch.tensor([100, 200]), "iscrowd": torch.tensor([0, 1])}
        >>> cleared = AlbumentationsWrapper._clear_per_instance_fields(target, 2)
        >>> cleared["area"].shape
        torch.Size([0])
        """
        # Image-level fields shared with the torchvision backend (IMAGE_LEVEL_TARGET_FIELDS),
        # plus ``boxes``/``labels`` which are handled separately. ``labels`` stays global here
        # because the Albumentations pipeline re-syncs it from ``category_ids`` (its label_field)
        # after the transform, so it must NOT be sliced by this per-instance filter — unlike the
        # torchvision path in ``_torchvision.py``, which filters ``labels`` directly with its keep mask.
        global_fields = {"boxes", "labels"} | IMAGE_LEVEL_TARGET_FIELDS

        result: dict[str, Any] = {}
        for key, value in target.items():
            if key in global_fields:
                continue
            if torch.is_tensor(value):
                if value.ndim >= 1 and value.shape[0] == num_boxes:
                    result[key] = value.new_empty((0, *value.shape[1:]))
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                if len(value) == num_boxes:
                    result[key] = []
        return result

    @staticmethod
    def _filter_per_instance_fields(target: dict[str, Any], num_boxes: int, kept_idxs: list[int]) -> dict[str, Any]:
        """Filter per-instance fields to match kept box indices.

        >>> import torch
        >>> target = {"area": torch.tensor([100, 200, 300]), "iscrowd": torch.tensor([0, 0, 1])}
        >>> filtered = AlbumentationsWrapper._filter_per_instance_fields(target, 3, [0, 2])
        >>> filtered["area"].tolist()
        [100, 300]
        """
        # Image-level fields shared with the torchvision backend (IMAGE_LEVEL_TARGET_FIELDS),
        # plus ``boxes``/``labels`` which are handled separately. ``labels`` stays global here
        # because the Albumentations pipeline re-syncs it from ``category_ids`` (its label_field)
        # after the transform, so it must NOT be sliced by this per-instance filter — unlike the
        # torchvision path in ``_torchvision.py``, which filters ``labels`` directly with its keep mask.
        global_fields = {"boxes", "labels"} | IMAGE_LEVEL_TARGET_FIELDS

        result: dict[str, Any] = {}
        kept_idxs_tensor = torch.as_tensor(kept_idxs, dtype=torch.long)
        for key, value in target.items():
            if key in global_fields:
                continue
            if torch.is_tensor(value):
                if value.ndim >= 1 and value.shape[0] == num_boxes:
                    result[key] = value[kept_idxs_tensor]
            elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                if len(value) == num_boxes:
                    result[key] = [value[i] for i in kept_idxs]
        return result

    @staticmethod
    def _sync_boxes_with_masks(
        masks_aug: list[NDArray[Any]],
        bboxes_aug: Any,
        kept_idxs: list[int],
        category_ids: list[int],
        input_has_mask: NDArray[np.bool_],
    ) -> tuple[NDArray[np.bool_], NDArray[np.float32], list[int], list[int]]:
        """Re-derive boxes from transformed masks and drop instances whose mask left the canvas.

        Albumentations moves a box by its four corners only, so after a rotation or warp the box drifts from the
        mask, and an object pushed off the canvas can keep a partly visible box around an empty mask. For every
        instance that had foreground before the transform: drop it when its transformed mask is empty, otherwise
        replace its box by the mask's tight extent (exclusive end, as in ``pascal_voc``). Box-only instances (empty
        input mask, e.g. COCO annotations without a polygon) and source instances that appear more than once
        (reflecting border modes, whose copies share one composite mask) keep the Albumentations box.

        Args:
            masks_aug: Transformed masks, one per entry of ``kept_idxs``.
            bboxes_aug: Albumentations boxes aligned with ``kept_idxs``, shape ``(K, 4)``.
            kept_idxs: Original instance indices that survived the transform.
            category_ids: Category ids aligned with ``kept_idxs``.
            input_has_mask: Per original instance, whether its input mask had foreground.

        Returns:
            Tuple of stacked boolean masks ``(M, H, W)``, boxes ``(M, 4)``, ``kept_idxs`` and ``category_ids`` after
            pruning.

        >>> masks = [np.zeros((10, 10), dtype=np.uint8), np.zeros((10, 10), dtype=np.uint8)]
        >>> masks[1][2:5, 3:8] = 1
        >>> boxes = np.array([[0, 0, 4, 4], [0, 0, 9, 9]], dtype=np.float32)
        >>> out = AlbumentationsWrapper._sync_boxes_with_masks(masks, boxes, [0, 1], [7, 8], np.array([True, True]))
        >>> out[1].tolist(), out[2], out[3]
        ([[3.0, 2.0, 8.0, 5.0]], [1], [8])
        """
        if len(masks_aug) == 0:
            return np.zeros((0, 0, 0), dtype=bool), np.zeros((0, 4), dtype=np.float32), [], []
        stack: NDArray[np.bool_] = np.stack(masks_aug) > 0
        height, width = stack.shape[1:]
        rows: NDArray[np.bool_] = np.asarray(stack.any(axis=2))
        cols: NDArray[np.bool_] = np.asarray(stack.any(axis=1))
        has_foreground = rows.any(axis=1)
        y_min = rows.argmax(axis=1)
        y_max = height - rows[:, ::-1].argmax(axis=1)
        x_min = cols.argmax(axis=1)
        x_max = width - cols[:, ::-1].argmax(axis=1)
        mask_boxes = np.stack([x_min, y_min, x_max, y_max], axis=1).astype(np.float32)

        original = np.asarray(kept_idxs, dtype=np.int64)
        repeated = np.array([kept_idxs.count(i) > 1 for i in kept_idxs], dtype=bool)
        had_mask = input_has_mask[original]
        keep = ~had_mask | has_foreground
        use_mask_box = had_mask & has_foreground & ~repeated
        boxes = np.where(use_mask_box[:, None], mask_boxes, np.asarray(bboxes_aug, dtype=np.float32).reshape(-1, 4))
        keep_positions = np.flatnonzero(keep).tolist()
        return (
            stack[keep],
            boxes[keep].astype(np.float32),
            [kept_idxs[i] for i in keep_positions],
            [category_ids[i] for i in keep_positions],
        )

    def _apply_geometric_transform(
        self, image_np: NDArray[Any], target: dict[str, Any], labels: list[int]
    ) -> tuple[Image.Image | Tensor, dict[str, Any]]:
        """Apply geometric transform to image with boxes and optionally masks.

        Converts data to Albumentations format, applies the transform, and converts back to RF-DETR format. Handles box
        removal and per-instance field filtering. With masks, boxes are re-derived from the transformed masks and
        instances whose mask became empty are dropped (see ``_sync_boxes_with_masks``).

        Args:
            image_np: Numpy array of image in HWC format.
            target: Target dictionary with 'boxes' and optionally 'masks'.
            labels: List of category labels.

        Returns:
            Tuple of (transformed PIL Image, transformed target dict).

        >>> import torch
        >>> from albumentations import HorizontalFlip
        >>> wrapper = AlbumentationsWrapper(HorizontalFlip(p=1.0))
        >>> img = np.ones((100, 100, 3), dtype=np.uint8)
        >>> tgt = {"boxes": torch.tensor([[10, 20, 30, 40]]), "labels": torch.tensor([1])}
        >>> img_out, tgt_out = wrapper._apply_geometric_transform(img, tgt, [1])
        >>> tgt_out["boxes"].shape
        torch.Size([1, 4])
        """
        boxes_np = self._boxes_to_numpy(target["boxes"])
        num_boxes = boxes_np.shape[0]
        # Track indices to keep per-instance fields synchronized
        idxs = list(range(num_boxes))
        masks_list = None
        if "masks" in target:
            masks = target["masks"]
            masks_np = masks.cpu().numpy() if torch.is_tensor(masks) else np.array(masks)
            if masks_np.ndim != 3:
                raise ValueError(f"masks must have shape (N, H, W), got {masks_np.shape}")
            masks_np = masks_np.astype(np.uint8, copy=False)
            masks_list = [mask for mask in masks_np]
        keypoints_np = None
        if "keypoints" in target:
            keypoints_np = self._keypoints_to_numpy(target["keypoints"], num_boxes)
        # Filter out degenerate boxes (zero-width or zero-height) before passing to
        # Albumentations. Such boxes arise when an annotation sits exactly on or beyond
        # the image boundary so that x_min == x_max (or y_min == y_max) after clipping.
        # Albumentations' check_bboxes would raise ValueError for these inputs.
        if num_boxes > 0:
            valid_mask = (boxes_np[:, 2] > boxes_np[:, 0]) & (boxes_np[:, 3] > boxes_np[:, 1])
            if not valid_mask.all():
                valid_positions = np.where(valid_mask)[0].tolist()
                boxes_np = boxes_np[valid_mask]
                labels = [labels[i] for i in valid_positions]
                # idxs carries original indices so downstream _filter_per_instance_fields
                # can correctly slice fields from the un-filtered target.
                idxs = [idxs[i] for i in valid_positions]
        # Apply transform
        transform_kwargs = {"image": image_np, "bboxes": boxes_np, "category_ids": labels, "idxs": idxs}
        if masks_list is not None and len(masks_list) > 0:
            transform_kwargs["masks"] = masks_list
        if keypoints_np is not None:
            transform_kwargs.update(self._build_albu_keypoints(keypoints_np, idxs))
        else:
            transform_kwargs.update(
                {
                    "keypoints": [],
                    "keypoint_instance_ids": [],
                    "keypoint_point_ids": [],
                    "keypoint_visibility": [],
                }
            )
        if keypoints_np is None:
            augmented = self.transform(**transform_kwargs)
        else:
            # Adapt selected leaves without changing image or box geometry.
            with _align_albu_keypoint_transforms(self.transform):
                augmented = self.transform(**transform_kwargs)
        target_out: dict[str, Any] = target.copy()
        bboxes_aug = augmented["bboxes"]
        category_ids = augmented["category_ids"]
        kept_idxs = [int(idx) for idx in augmented.get("idxs", idxs)]

        masks_stack = None
        if masks_list is not None and "masks" in augmented:
            input_has_mask = np.asarray(masks_np.reshape(num_boxes, -1).any(axis=1))
            masks_aug = [augmented["masks"][int(i)] for i in kept_idxs]
            masks_stack, bboxes_aug, kept_idxs, category_ids = self._sync_boxes_with_masks(
                masks_aug, bboxes_aug, kept_idxs, category_ids, input_has_mask
            )

        # Update target with transformed boxes and labels
        if len(bboxes_aug) == 0:
            target_out["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
            target_out["labels"] = torch.zeros((0,), dtype=torch.long)
            target_out.update(self._clear_per_instance_fields(target, num_boxes))
            # Override masks after _clear_per_instance_fields to ensure bool dtype.
            if "masks" in target:
                aug_height, aug_width = augmented["image"].shape[:2]
                target_out["masks"] = torch.zeros((0, aug_height, aug_width), dtype=torch.bool)
        else:
            target_out["boxes"] = torch.as_tensor(bboxes_aug, dtype=torch.float32).reshape(-1, 4)
            target_out["labels"] = torch.tensor(category_ids, dtype=torch.long)
            target_out.update(self._filter_per_instance_fields(target, num_boxes, kept_idxs))
            # Recompute area from the transformed box coordinates so it stays consistent with
            # the new image scale (e.g. after resize the original COCO area values are stale).
            if "area" in target_out:
                boxes = target_out["boxes"]
                target_out["area"] = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if keypoints_np is not None:
                target_out["keypoints"] = self._resolve_keypoint_swap(augmented, kept_idxs, keypoints_np)
            if masks_list is not None and "masks" in augmented:
                target_out["masks"] = torch.as_tensor(masks_stack, dtype=torch.bool)
        image_out = self._image_from_output(image_np, augmented)
        return image_out, target_out

    def __call__(
        self, image: PIL.Image.Image | Tensor, target: dict[str, Any] | None
    ) -> tuple[PIL.Image.Image | Tensor, dict[str, Any] | None]:
        """Apply the Albumentations transform to image and target.

        This method handles the data format conversion between RF-DETR and Albumentations:
        1. Converts PIL Image or CPU tensor to numpy array (required by Albumentations)
        2. Converts PyTorch tensors to numpy/lists (required by Albumentations)
        3. Applies the transform
        4. Converts results back to the original image representation and PyTorch targets

        For geometric transforms with bounding boxes, this method also:
        - Validates box shapes and coordinates
        - Handles boxes that may be removed by the transform (e.g., cropped out)
        - Ensures labels stay synchronized with their corresponding boxes
        - Transforms masks when present to stay aligned with the image

        Args:
            image: Input PIL Image or CPU float tensor in CHW format.
            target: Target dictionary containing:
                - 'labels': PyTorch tensor of shape (N,) with class labels
                - 'boxes' (optional): PyTorch tensor of shape (N, 4) in (x1, y1, x2, y2) format
                - 'masks' (optional): PyTorch tensor of shape (N, H, W) with instance segmentation masks.
                  For geometric transforms, masks are transformed alongside boxes to maintain alignment. Requires
                  'boxes' to be present; a warning is logged if masks exist without boxes.
                Pass ``None`` for inference scenarios where no ground-truth annotations are available.

        Returns:
            Tuple of (transformed_image, transformed_target):
                - transformed_image: PIL Image or tensor after augmentation
                - transformed_target: Dictionary with augmented boxes and labels, or ``None`` if
                  ``target`` was ``None``.

        Raises:
            TypeError: If target is not a dictionary (and not None).
            KeyError: If target doesn't contain 'labels' key.
            ValueError: If boxes don't have shape (N, 4), or the transform changed the number of image channels.

        Examples:
            >>> from albumentations import HorizontalFlip
            >>> wrapper = AlbumentationsWrapper(HorizontalFlip(p=1.0))
            >>> image = Image.new('RGB', (100, 100))
            >>> target = {"boxes": torch.tensor([[10, 20, 90, 80]]), "labels": torch.tensor([1])}
            >>> aug_image, aug_target = wrapper(image, target)
        """
        self._seed_in_worker()

        # === Inference mode: no ground-truth annotations ===
        if target is None:
            image_np = image.permute(1, 2, 0).numpy() if isinstance(image, Tensor) else np.array(image)
            if self._is_geometric:
                # Geometric A.Compose requires label_fields even when there are no boxes
                augmented = self.transform(
                    image=image_np,
                    bboxes=[],
                    category_ids=[],
                    idxs=[],
                    keypoints=[],
                    keypoint_instance_ids=[],
                    keypoint_point_ids=[],
                    keypoint_visibility=[],
                )
            else:
                augmented = self.transform(image=image_np)
            return self._image_from_output(image_np, augmented), None

        # === Input Validation ===
        if not isinstance(target, dict):
            raise TypeError(f"target must be a dictionary, got {type(target)}")
        if "labels" not in target:
            raise KeyError("target must contain 'labels' key")

        # === Format Conversion: PyTorch/PIL → Albumentations ===
        # Convert PIL Image to numpy array (HWC format expected by Albumentations)
        image_np = image.permute(1, 2, 0).numpy() if isinstance(image, Tensor) else np.array(image)

        # Convert labels tensor to Python list (required by Albumentations category_ids)
        labels = target["labels"].cpu().tolist() if torch.is_tensor(target["labels"]) else list(target["labels"])

        # === Apply Transform ===
        if self._is_geometric and "masks" in target and "boxes" not in target:
            logger.warning(
                "AlbumentationsWrapper: geometric transform requested with 'masks' but without 'boxes'. "
                "Masks will not be geometrically transformed because bounding boxes are missing."
            )
        if self._is_geometric and "boxes" in target:
            # Geometric path: transform image and boxes together
            image_out, target_out = self._apply_geometric_transform(image_np, target, labels)
        else:
            # Non-geometric path: transform image only
            augmented = self.transform(image=image_np)
            image_out = self._image_from_output(image_np, augmented)
            target_out = target.copy()

        # Ensure 'size' (if present) matches the transformed image size (h, w)
        if "size" in target_out:
            # PIL.Image.size is (width, height); many detectors expect (height, width)
            height, width = image_out.shape[-2:] if isinstance(image_out, Tensor) else image_out.size[::-1]
            target_out["size"] = torch.as_tensor([height, width], dtype=torch.int64)
        return image_out, target_out

    @staticmethod
    def from_config(
        config_dict: dict[str, Any] | list[dict[str, Any]],
        keypoint_flip_pairs: list[int] | None = None,
        strict: bool = False,
    ) -> list[AlbumentationsWrapper]:
        """Build a list of :class:`AlbumentationsWrapper` instances from a config.

        Supports both a flat dictionary format (backward-compatible) and a list format that allows duplicate transform
        names and explicit ordering. Container transforms (``OneOf``, ``SomeOf``, ``Sequential``) may be nested
        arbitrarily deep.

        **Dict format** (existing, backward-compatible)::

            config = {
                "HorizontalFlip": {"p": 0.5},
                "Rotate": {"limit": 45, "p": 0.3},
                "OneOf": {
                    "transforms": [
                        {"HorizontalFlip": {"p": 1.0}},
                        {"VerticalFlip": {"p": 1.0}},
                    ],
                },
            }

        **List format** (new; useful when you need two entries with the same name or when explicit order matters)::

            config = [
                {"HorizontalFlip": {"p": 0.5}},
                {"OneOf": {
                    "transforms": [
                        {"Rotate": {"limit": 45, "p": 1.0}},
                        {"ShiftScaleRotate": {"p": 1.0}},
                    ],
                }},
            ]

        **Shorthand for container ``transforms`` list** -- when a container key's value is a *list* rather than a dict,
        it is interpreted as the ``transforms`` parameter::

            {"OneOf": [{"HorizontalFlip": {"p": 1.0}}, {"VerticalFlip": {"p": 1.0}}]}

        Args:
            config_dict: Augmentation configuration -- either a ``dict`` mapping
                transform names to parameter dicts, or a ``list`` of single-key dicts ``{name: params}``.
            keypoint_flip_pairs: Joint index pairs for swapping left/right keypoints after a horizontal
                flip (e.g. ``[0, 1, 2, 3]`` swaps joint 0↔1 and 2↔3). Pass ``None`` (default) for
                detection pipelines where horizontal flips are always permitted. Pass an empty list
                ``[]`` to mark a keypoint pipeline without any defined flip pairs -- horizontal-flip
                augmentations are then disabled until flip-pair swapping is implemented.
            strict: When ``True``, a transform that fails to build raises :class:`RuntimeError`
                instead of being logged and skipped. Use for internally-generated pipelines (e.g. the
                required resize stack) where a silently dropped transform would corrupt the output shape.
                Defaults to ``False`` for user augmentation configs, which stay lenient.

        Returns:
            List of :class:`AlbumentationsWrapper` instances in config order.

        Raises:
            ImportError: If Albumentations is not installed.
            TypeError: If *config_dict* is neither a ``dict`` nor a ``list``.
            RuntimeError: If ``strict=True`` and a transform fails to build.

        Examples:
            >>> config = {
            ...     "HorizontalFlip": {"p": 0.5},
            ...     "Rotate": {"limit": 45, "p": 0.3},
            ...     "GaussianBlur": {"p": 0.2}
            ... }
            >>> transforms = AlbumentationsWrapper.from_config(config)  # doctest: +ELLIPSIS
            [...] [INFO] rf-detr - Built 3 Albumentations transforms from config
            >>> [t.transform.transforms[0].__class__.__name__ for t in transforms]
            ['HorizontalFlip', 'Rotate', 'GaussianBlur']

        Note:
            Invalid transforms or invalid parameters are logged and skipped gracefully.
        """
        original_config_empty = isinstance(config_dict, (dict, list)) and len(config_dict) == 0
        config_dict = filter_keypoint_hflip_augmentations(
            config_dict,
            include_keypoints=keypoint_flip_pairs is not None and not keypoint_flip_pairs,
            warn=logger.warning,
        )
        if isinstance(config_dict, list):
            entries = config_dict
        elif isinstance(config_dict, dict):
            entries = [{k: v} for k, v in config_dict.items()]
        else:
            raise TypeError(f"config_dict must be a dictionary or list, got {type(config_dict)}")

        if not entries:
            if not original_config_empty:
                return []
            logger.warning("Empty augmentation config provided, no transforms will be applied")
            return []

        if alb is None:
            raise ImportError(
                "Custom Albumentations augmentations require the optional augmentation extra. "
                "Install with: pip install 'rfdetr[augment]'"
            )

        transforms = []
        for entry in entries:
            if not isinstance(entry, dict) or len(entry) != 1:
                logger.warning(
                    "Skipping invalid config entry (must be a single-key dict): %r",
                    entry,
                )
                continue
            aug_name, params = next(iter(entry.items()))

            # Shorthand: container value is a list -> treat as {"transforms": [...]}
            if isinstance(params, list) and aug_name in ALBUMENTATIONS_CONTAINERS:
                params = {"transforms": params}

            if not isinstance(params, dict):
                logger.warning(
                    "Skipping %s: parameters must be a dictionary, got %s",
                    aug_name,
                    type(params).__name__,
                )
                continue

            try:
                transform = _build_albu_transform(aug_name, params)
                transforms.append(AlbumentationsWrapper(transform, keypoint_flip_pairs=keypoint_flip_pairs))
            except Exception as e:
                if strict:
                    raise RuntimeError(f"Failed to build required transform {aug_name!r}: {e}") from e
                logger.warning(
                    "Failed to initialize %s with params %r: %s. Skipping.",
                    aug_name,
                    params,
                    e,
                )
                continue

        logger.info("Built %d Albumentations transforms from config", len(transforms))
        return transforms
