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
"""COCO dataset which returns image_id for evaluation.

Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Container, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, TypeAlias, cast

import torch
import torch.utils.data
import torchvision
from PIL import Image
from torch import Tensor
from torchvision.transforms.v2 import ToDtype, ToImage, functional

from rfdetr.config import AugmentationBackend, MultiScale
from rfdetr.datasets._aug_utils import _warn_keypoint_hflip_disabled, resolve_keypoint_flip_pairs
from rfdetr.datasets._pillow_worker import image_mode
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
from rfdetr.datasets.io_utils import (
    _warn_if_labels_follow_stored_pixels,
    decode_pil_image,
    read_image_or_substitute,
)
from rfdetr.datasets.kornia_transforms import (
    KorniaPreResize,
    _pixel_affine_requires_albumentations,
    is_gpu_postprocess,
    resolve_backend_for_build,
    split_aug_config_for_gpu,
)
from rfdetr.datasets.transforms import AlbumentationsWrapper, Normalize
from rfdetr.utilities.logger import get_logger
from rfdetr.utilities.shapes import as_pair

logger = get_logger()

_COCO_MAX_SIZE = 1333

#: A resolution or resize target: a side length, or ``(height, width)``.
_Resolution: TypeAlias = int | tuple[int, int]


def is_valid_coco_dataset(dataset_dir: str) -> bool:
    return (Path(dataset_dir) / "train" / "_annotations.coco.json").exists()


# Values a COCO export uses to say "this category has no parent".
_SUPERCATEGORY_PLACEHOLDERS: frozenset[str | None] = frozenset({"", "none", "null", None})


def annotated_category_ids(coco_data: dict[str, Any]) -> set[int]:
    """Collect the category ids referenced by at least one annotation of a parsed COCO file.

    Args:
        coco_data: Parsed COCO JSON. A missing ``annotations`` key yields an empty set.

    Returns:
        Category ids carrying at least one annotation.

    Examples:
        >>> annotated_category_ids({"annotations": [{"category_id": 3}, {"category_id": 3}]})
        {3}
        >>> annotated_category_ids({"categories": []})
        set()
    """
    return {int(annotation["category_id"]) for annotation in coco_data.get("annotations", [])}


def _category_name(category: dict[str, Any]) -> str:
    """Return a category's ``name``, failing with an actionable message when the field is absent."""
    try:
        return cast(str, category["name"])
    except KeyError:
        raise KeyError(
            f"COCO category {category.get('id', '?')} is missing the required 'name' field; "
            "every entry of the 'categories' list needs an 'id' and a 'name'."
        ) from None


def _normalized_category_id(category: dict[str, Any]) -> int | None:
    """Return a category's integer ID or ``None`` when it cannot be converted."""
    try:
        return int(category["id"])
    except (KeyError, OverflowError, TypeError, ValueError):
        return None


def filter_parent_categories(
    categories: list[dict[str, Any]],
    annotated_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Drop unannotated grouping nodes from a COCO ``categories`` list.

    Roboflow COCO exports prepend a synthetic root category (``supercategory: "none"``) whose name is reused as the
    ``supercategory`` of every real class. It carries no annotations, yet it consumes a model output slot once the
    category list is turned into contiguous label indices. Removing it keeps class names, class count and label
    remapping in agreement (GitHub #609).

    A category is dropped when it is named as another category's ``supercategory`` **and** no annotation references its
    id. A category whose own ``supercategory`` equals its own ``name`` — the COCO convention for a top-level class such
    as ``{"name": "person", "supercategory": "person"}`` — is not a parent of itself and is therefore kept; the same
    name still counts as a parent when a *different* category groups under it. The annotation guard keeps genuinely
    labelled parents of hierarchical datasets, and is applied per category by its own ``id`` — categories sharing a
    ``name`` are judged independently, so an annotated leaf is never dropped alongside a same-named grouping node. Ids
    are coerced to ``int`` before that lookup, so exports shipping string ids still match ``annotated_ids``. Flat
    datasets — every ``supercategory`` a placeholder — are returned untouched, as is any input where filtering would
    remove everything.

    Args:
        categories: Raw COCO ``categories`` entries; each needs an ``id`` and a ``name``.
        annotated_ids: Category ids carrying at least one annotation, typically from
            :func:`annotated_category_ids`. ``None`` treats every category as unannotated, which is the right default
            when only the category list is available.

    Returns:
        The kept categories, sorted by ``id``.

    Examples:
        >>> categories = [
        ...     {"id": 0, "name": "eggmasses", "supercategory": "none"},
        ...     {"id": 1, "name": "stake", "supercategory": "eggmasses"},
        ...     {"id": 2, "name": "tree", "supercategory": "eggmasses"},
        ... ]
        >>> [category["name"] for category in filter_parent_categories(categories, {1, 2})]
        ['stake', 'tree']
        >>> [category["name"] for category in filter_parent_categories(categories, {0, 1, 2})]
        ['eggmasses', 'stake', 'tree']
        >>> self_parented = [
        ...     {"id": 1, "name": "person", "supercategory": "person"},
        ...     {"id": 2, "name": "vehicle", "supercategory": "none"},
        ...     {"id": 3, "name": "car", "supercategory": "vehicle"},
        ... ]
        >>> [category["name"] for category in filter_parent_categories(self_parented, {3})]
        ['person', 'car']
    """
    ordered = sorted(
        categories,
        key=lambda category: (
            _normalized_category_id(category) is None,
            _normalized_category_id(category) or 0,
        ),
    )
    supercategories = [(category.get("supercategory", "none"), category.get("name")) for category in ordered]
    parents = {
        supercategory
        for supercategory, name in supercategories
        if supercategory not in _SUPERCATEGORY_PLACEHOLDERS and supercategory != name
    }
    if not parents:
        return ordered

    annotated = {int(category_id) for category_id in (annotated_ids or set()) if isinstance(category_id, (int, str))}
    kept = [
        category
        for category in ordered
        if not (_category_name(category) in parents and _normalized_category_id(category) not in annotated)
    ]
    # Safety fallback for pathological inputs where every category is a parent of another.
    return kept or ordered


class _DuplicateCocoIdError(ValueError):
    """Identify a duplicate record even when a caller tolerates malformed metadata."""


def _check_unique_ids(ids: Iterable[Any], collection: str, ann_file: str | Path) -> None:
    """Reject duplicate IDs within a COCO collection.

    Args:
        ids: Record IDs as used by the index or label mapping.
        collection: COCO collection being indexed.
        ann_file: Source annotation file.

    Raises:
        ValueError: If two records share a key.
    """
    seen: set[Any] = set()
    for record_id in ids:
        if record_id in seen:
            raise _DuplicateCocoIdError(f"Duplicate ID {record_id!r} in COCO {collection} in {ann_file}.")
        seen.add(record_id)


class _UnmatchedCocoAnnotationError(ValueError):
    """Identify an annotation of no image even when a caller tolerates malformed metadata."""


def _check_annotations_match_images(
    annotation_image_ids: Iterable[Any], image_ids: Container[Any], ann_file: str | Path
) -> None:
    """Reject an annotation whose ``image_id`` matches no image of the split.

    Only listed images are sampled, so such an annotation would never reach a target, yet its category would still
    count as annotated when label indices are assigned.

    Args:
        annotation_image_ids: ``image_id`` of each annotation.
        image_ids: IDs of the split's images.
        ann_file: Source annotation file, named in the error.

    Raises:
        ValueError: If an annotation's ``image_id`` is not in *image_ids*.

    Examples:
        >>> _check_annotations_match_images([1, 1, 2], {1, 2}, "train.json")
        >>> _check_annotations_match_images([1, 99], {1}, "train.json")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        rfdetr.datasets.coco._UnmatchedCocoAnnotationError: train.json: annotation image_id 99 matches no image. ...
    """
    for image_id in annotation_image_ids:
        if image_id not in image_ids:
            raise _UnmatchedCocoAnnotationError(
                f"{ann_file}: annotation image_id {image_id!r} matches no image. "
                "Check that images[].id and annotations[].image_id use the same values and types."
            )


def _train_split_label_space(dataset_root: Path) -> tuple[dict[int, int] | None, list[dict[str, Any]]]:
    """Derive the train split's ``category_id`` → label-index mapping so the other splits can reuse it.

    Label indices are positions in the filtered category list, so a grouping category annotated in one split but not
    in another would receive a different index per split — silently shifting every later label of the smaller split.
    Deriving the mapping once from ``train`` — the split :meth:`RFDETR._detect_num_classes_for_training` and
    :meth:`RFDETR._load_classes` already read — keeps validation and test targets aligned with the label space the
    model is trained on.

    Args:
        dataset_root: Roboflow dataset root holding the ``train``/``valid``/``test`` split directories.

    Returns:
        The mapping and the categories it indexes, or ``(None, [])`` when the train annotation file is missing
        or unreadable and the caller keeps the split-local mapping.

    Raises:
        ValueError: If the train annotations repeat a record ID or hold an annotation whose ``image_id`` matches no
            image: the train reader rejects that file, so it cannot define the label space either.
    """
    train_ann_file = dataset_root / "train" / "_annotations.coco.json"
    if not train_ann_file.exists():
        return None, []
    try:
        with open(train_ann_file, encoding="utf-8") as file:
            train_annotations = json.load(file)
        categories = train_annotations["categories"]
        # A filtered category can hide a duplicate, and duplicate annotations can keep a grouping category.
        # An unannotated grouping record may have no ID in the metadata used to derive this map.
        for collection, records in (
            ("images", train_annotations.get("images", [])),
            ("categories", categories),
            ("annotations", train_annotations.get("annotations", [])),
        ):
            _check_unique_ids((record["id"] for record in records if "id" in record), collection, train_ann_file)
        # The train reader refuses these too; counting them could keep a grouping category only they annotate.
        _check_annotations_match_images(
            (annotation["image_id"] for annotation in train_annotations.get("annotations", [])),
            {image["id"] for image in train_annotations.get("images", [])},
            train_ann_file,
        )
        kept = filter_parent_categories(categories, annotated_category_ids(train_annotations))
        category_ids = [int(category["id"]) for category in kept]
        _check_unique_ids(category_ids, "categories", train_ann_file)
    except (_DuplicateCocoIdError, _UnmatchedCocoAnnotationError):
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning(
            "Could not derive the train-split label mapping from %s (%s); falling back to this split's own mapping. "
            "Its label indices may diverge from the ones training used.",
            train_ann_file,
            exc,
        )
        return None, []
    return {category_id: label for label, category_id in enumerate(category_ids)}, kept


def _warn_on_category_name_mismatch(
    train_categories: Sequence[dict[str, Any]],
    split_categories: Sequence[dict[str, Any]],
    split: str,
    cat2label: dict[int, int] | None,
) -> None:
    """Report the first conflicting name for a shared label without changing the training label space.

    Args:
        train_categories: Category records from training.
        split_categories: Evaluation categories, possibly reordered or incomplete.
        split: Evaluation split name.
        cat2label: Training label mapping, or ``None`` for raw category IDs.
    """
    names = {_normalized_category_id(cat): cat.get("name") for cat in train_categories}
    for category in split_categories:
        category_id = _normalized_category_id(category)
        if category_id is None or (cat2label is not None and category_id not in cat2label):
            continue
        train_name = names.get(category_id)
        name = category.get("name")
        if train_name is not None and name is not None and train_name != name:
            warnings.warn(
                f"COCO category ID {category_id} is {train_name!r} in train but {name!r} in {split}. "
                "Evaluation uses the training label mapping. Check category IDs and names across splits.",
                UserWarning,
                stacklevel=3,
            )
            return


def _category_ids_with_keypoints(coco: Any) -> list[int]:
    """Return sorted COCO category ids that carry keypoint metadata or annotations."""
    category_ids = {
        int(cat_id) for cat_id, category in coco.cats.items() if category.get("keypoints") or category.get("skeleton")
    }
    if category_ids:
        return sorted(category_ids)

    for annotation in coco.anns.values():
        if annotation.get("keypoints") or int(annotation.get("num_keypoints", 0)) > 0:
            category_ids.add(int(annotation["category_id"]))
    return sorted(category_ids)


def _build_keypoint_cat2label(coco: Any, num_keypoints_per_class: list[int] | None) -> dict[int, int]:
    """Map COCO category ids onto model label slots that have keypoint capacity.

    RF-DETR keypoint schemas are indexed by model label. The preview person-keypoint schema is ``[17]``: label slot
    ``0`` owns the 17 COCO person keypoints. Legacy checkpoints may still use a background-first ``[0, 17]`` schema
    where slot ``0`` is reserved (0 keypoints) and slot ``1`` is person. This helper maps keypoint-bearing categories
    onto slots with a non-zero keypoint count (``count > 0``), so both layouts keep supervision aligned. For multi-class
    keypoint training supply e.g. ``[17, 4]`` where each non-zero entry corresponds to a keypoint-bearing category in
    ascending COCO category ID order.
    """
    schema = list(num_keypoints_per_class or [])
    active_slots = [idx for idx, count in enumerate(schema) if count > 0]
    if not active_slots:
        raise ValueError(
            "Keypoint COCO dataset requested, but num_keypoints_per_class has no active keypoint slots. "
            "Provide a schema such as [17] for the keypoint preview model."
        )

    keypoint_cat_ids = _category_ids_with_keypoints(coco)
    if not keypoint_cat_ids:
        raise ValueError(
            "Keypoint COCO dataset has no keypoint category metadata and no keypoint annotations. "
            "Expected COCO categories with a 'keypoints' field or annotations with 'keypoints'/'num_keypoints'."
        )
    if len(keypoint_cat_ids) > len(active_slots):
        raise ValueError(
            "Keypoint COCO dataset has more keypoint-bearing categories "
            f"({len(keypoint_cat_ids)}) than active schema slots ({len(active_slots)}). "
            "Multi-class keypoint training needs an explicit num_keypoints_per_class schema."
        )

    sorted_cat_ids = sorted(int(cat_id) for cat_id in coco.cats.keys())
    required_slots = max(len(sorted_cat_ids), max(active_slots) + 1)
    assigned_slots: set[int] = set()
    cat2label: dict[int, int] = {}

    for cat_id, slot in zip(keypoint_cat_ids, active_slots):
        if slot >= required_slots:
            raise ValueError(
                f"Keypoint schema slot {slot} for category_id {cat_id} exceeds the detected class count "
                f"({len(sorted_cat_ids)}). Pass num_classes large enough to include this keypoint label slot."
            )
        cat2label[cat_id] = slot
        assigned_slots.add(slot)

    free_slots = [slot for slot in range(required_slots) if slot not in assigned_slots]
    for cat_id in sorted_cat_ids:
        if cat_id in cat2label:
            continue
        if not free_slots:
            raise ValueError(f"No free model label slots remain for non-keypoint category_id {cat_id}.")
        cat2label[cat_id] = free_slots.pop(0)

    return cat2label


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

    * Non-train splits.  :class:`~rfdetr.datasets.coco_eval.CocoEvaluator` scores predictions against the unscaled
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


def scale_coco_annotation(annotation: dict[str, Any], x_scale: float, y_scale: float) -> dict[str, Any]:
    """Return a COCO annotation scaled into its decoded image coordinate space.

    Needed when an image is decoded at a reduced scale (see :meth:`CocoDetection._decode_image`): ``ConvertCoco`` clamps
    boxes to the decoded image size, so annotations must move into the decoded image's coordinate space first. JPEG
    draft dimensions round each axis independently, so boxes, polygon points, keypoints, and area use separate x/y
    factors.
    Keypoint visibility, ``iscrowd``, and every other field are copied unchanged. RLE ``segmentation`` cannot be scaled
    this way, which is why :func:`draft_size_for_transforms` refuses to draft mask datasets.

    Args:
        annotation: One COCO annotation dict.  Not mutated.
        x_scale: Horizontal decoded-to-source ratio.
        y_scale: Vertical decoded-to-source ratio.

    Returns:
        Scaled copy of the annotation.

    Examples:
        >>> scale_coco_annotation({"bbox": [10, 20, 30, 40], "area": 1200, "category_id": 1}, 0.5, 0.25)
        {'bbox': [5.0, 5.0, 15.0, 10.0], 'area': 150.0, 'category_id': 1}
        >>> scale_coco_annotation({"keypoints": [10, 20, 2]}, 0.5, 0.25)
        {'keypoints': [5.0, 5.0, 2]}
    """
    scaled = dict(annotation)
    if "bbox" in scaled:
        x, y, width, height = scaled["bbox"]
        scaled["bbox"] = [x * x_scale, y * y_scale, width * x_scale, height * y_scale]
    if "area" in scaled:
        scaled["area"] = scaled["area"] * x_scale * y_scale
    segmentation = scaled.get("segmentation")
    if segmentation and not _is_rle(segmentation):
        scaled["segmentation"] = [
            [value * (x_scale if index % 2 == 0 else y_scale) for index, value in enumerate(polygon)]
            for polygon in segmentation
        ]
    keypoints = scaled.get("keypoints")
    if keypoints:
        scaled["keypoints"] = [
            value if index % 3 == 2 else value * (x_scale if index % 3 == 0 else y_scale)
            for index, value in enumerate(keypoints)
        ]
    return scaled


def _enclosing_polygons(segmentation: list[Any]) -> list[Any]:
    """Return the parts of a COCO polygon segmentation that have at least three points.

    ``pycocotools.mask.frPyObjects`` picks the input format from the length of the first part alone: four values are
    read as an ``[x, y, w, h]`` box, which raises a ``TypeError`` for a list, and an empty part raises ``Exception``. A
    part with fewer than three points encloses no area, so dropping it leaves the rasterised mask unchanged. Only a flat
    list of numbers is judged by its length: any other part, such as an uncompressed-RLE dict or a nested list of
    ``[x, y]`` pairs, is kept so ``pycocotools`` handles or rejects it exactly as it did before.

    Args:
        segmentation: A polygon segmentation, one flat ``[x1, y1, x2, y2, ...]`` list per part.

    Returns:
        The parts that are not a flat list of fewer than six coordinates, in their original order.

    Examples:
        >>> _enclosing_polygons([[1, 1, 8, 8], [0, 0, 5, 0, 5, 5], []])
        [[0, 0, 5, 0, 5, 5]]
        >>> _enclosing_polygons([{"counts": [4, 2], "size": [2, 3]}])
        [{'counts': [4, 2], 'size': [2, 3]}]
    """
    return [part for part in segmentation if not _is_degenerate_part(part)]


def _is_degenerate_part(part: Any) -> bool:
    """Check whether a polygon part is a flat list of numbers that holds fewer than three points.

    Args:
        part: One element of a COCO polygon segmentation.

    Returns:
        ``True`` for a flat list or tuple of fewer than six values; ``False`` for a longer one and for any part that
        is not a flat list of numbers.

    Examples:
        >>> _is_degenerate_part([30, 20, 70, 50])
        True
        >>> _is_degenerate_part([[0, 0], [5, 0], [5, 5]])
        False
    """
    return (
        isinstance(part, (list, tuple))
        and len(part) < 6
        and not any(isinstance(value, (list, tuple, dict)) for value in part)
    )


def _is_rle(segmentation: Any) -> bool:
    """Check whether a COCO segmentation entry is in RLE format.

    RLE annotations are dicts with ``"counts"`` and ``"size"`` keys, as opposed to polygon annotations which are lists
    of coordinate arrays. This is a structural check only — it verifies key presence but does not validate value types.
    A dict with counts=None will pass this check but fail downstream in convert_coco_poly_to_mask.

    Args:
        segmentation: A single COCO segmentation annotation entry.

    Returns:
        ``True`` if the entry looks like an RLE dict, ``False`` otherwise.
    """
    return isinstance(segmentation, dict) and "counts" in segmentation and "size" in segmentation


def convert_coco_poly_to_mask(segmentations: list[Any], height: int, width: int) -> Tensor:
    """Convert COCO segmentation annotations to a binary mask tensor of shape ``[N, H, W]``.

    Supports both polygon and RLE (Run-Length Encoding) annotation formats. Polygon annotations (lists of coordinate
    arrays) are rasterised via ``pycocotools.mask.frPyObjects``.  RLE annotations (dicts with ``"counts"`` and
    ``"size"`` keys; ``counts`` may be str or bytes for compressed RLE, or list of ints for uncompressed RLE) are
    decoded directly, skipping the polygon-to-RLE conversion step.

    A flat polygon part with fewer than three points encloses no area and is skipped before rasterisation. An instance
    left with no part, like one with an empty or ``None`` segmentation, gets an all-zero mask and keeps its row.

    Args:
        segmentations: Per-instance segmentation annotations.  Each element is
            either a polygon list (``[[x1, y1, x2, y2, ...], ...]``), an RLE dict (``{"counts": ..., "size": [H, W]}``),
            or ``None`` / empty for instances without a mask. Dicts must be valid COCO RLE annotations with non-empty
            ``"counts"`` and ``"size"`` fields.
        height: Image height in pixels (used for polygon rasterisation).
        width: Image width in pixels (used for polygon rasterisation).

    Returns:
        A ``uint8`` tensor of shape ``(N, H, W)`` where each slice is a binary mask for one instance.  Returns a ``(0,
        H, W)`` tensor when *segmentations* is empty.
    """
    import pycocotools.mask as coco_mask

    masks = []
    for segmentation in segmentations:
        if segmentation is None or (not isinstance(segmentation, dict) and len(segmentation) == 0):
            # empty segmentation for this instance
            masks.append(torch.zeros((height, width), dtype=torch.uint8))
            continue
        if _is_rle(segmentation):
            counts = segmentation["counts"]
            if not isinstance(counts, (str, bytes, list)):
                raise ValueError(
                    f"RLE segmentation has unsupported counts type {type(counts).__name__!r}; "
                    "expected str, bytes, or list"
                )
            if isinstance(counts, (str, bytes)):
                # Compressed RLE — decode directly, skip frPyObjects
                rles = [segmentation]
            else:
                # Uncompressed RLE (counts is a list of ints) — compress first
                rles = [coco_mask.frPyObjects(segmentation, height, width)]
        else:
            if isinstance(segmentation, list):
                segmentation = _enclosing_polygons(segmentation)
                if not segmentation:
                    # every part is shorter than three points, so the instance has no mask area
                    masks.append(torch.zeros((height, width), dtype=torch.uint8))
                    continue
            rles = coco_mask.frPyObjects(segmentation, height, width)
        mask = coco_mask.decode(rles)
        if mask.ndim < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        # Keep return dtype stable across torch versions (any(...) may return bool).
        mask = mask.any(dim=2).to(torch.uint8)
        masks.append(mask)
    if len(masks) == 0:
        return torch.zeros((0, height, width), dtype=torch.uint8)
    return torch.stack(masks, dim=0)


class CrowdRegion(NamedTuple):
    """One ``iscrowd=1`` annotation in the form an evaluation metric's ground truth needs.

    Attributes:
        label: Class index in the dataset's label space (the ``category_id`` itself when the dataset does not remap).
        box: ``(x_min, y_min, x_max, y_max)`` in original-image pixels, from the annotation's ``bbox``.
        segmentation: The annotation's ``segmentation`` compressed to a single RLE dict by
            :func:`crowd_regions_from_coco`, the raw payload when it could not be compressed, or ``None`` when the
            annotation carries no mask. Decoded only for mask metrics.
    """

    label: int
    box: tuple[float, float, float, float]
    segmentation: list[Any] | dict[str, Any] | None


def _compressed_crowd_segmentation(
    segmentation: Any, height: int | None, width: int | None
) -> list[Any] | dict[str, Any] | None:
    """Compress one crowd annotation's ``segmentation`` to a single RLE dict, once per dataset.

    :func:`convert_coco_poly_to_mask` then takes its decode-only path on every batch that scores the region, instead
    of rasterising the same polygon again. The raw payload is handed back unchanged when it cannot be compressed —
    the annotation file carries no dimensions for the image, or ``pycocotools`` is not installed (it ships with the
    ``rfdetr[train]`` extra, and a box-only evaluation never decodes a crowd mask at all).

    Args:
        segmentation: The annotation's ``segmentation`` payload, or ``None``/empty when it has none.
        height: The annotation's image height, or ``None`` when the annotation file omits it.
        width: The annotation's image width, or ``None`` when the annotation file omits it.

    Returns:
        A compressed RLE dict; *segmentation* itself when it is already compressed or cannot be compressed; ``None``
        for a missing or empty payload, or a polygon payload with no part of at least three points.

    Examples:
        >>> _compressed_crowd_segmentation(None, 4, 4) is None
        True
        >>> _compressed_crowd_segmentation([[0, 0, 2, 0, 2, 2]], None, None)
        [[0, 0, 2, 0, 2, 2]]
        >>> _compressed_crowd_segmentation({"counts": b"04", "size": [4, 4]}, 4, 4)
        {'counts': b'04', 'size': [4, 4]}
    """
    if segmentation is None or (not isinstance(segmentation, dict) and len(segmentation) == 0):
        return None
    if isinstance(segmentation, list):
        segmentation = _enclosing_polygons(segmentation)
        if not segmentation:
            return None
    raw = cast("list[Any] | dict[str, Any]", segmentation)
    is_rle = _is_rle(segmentation)
    if is_rle and isinstance(segmentation.get("counts"), (str, bytes)):
        return raw
    if height is None or width is None:
        return raw
    try:
        import pycocotools.mask as coco_mask
    except ImportError:
        return raw
    converted = coco_mask.frPyObjects(segmentation, int(height), int(width))
    return cast("dict[str, Any]", coco_mask.merge([converted] if is_rle else converted))


def crowd_regions_from_coco(coco_api: Any) -> dict[int, list[CrowdRegion]]:
    """Group a COCO API's crowd annotations by image id, relabelled into the dataset's label space.

    :class:`ConvertCoco` drops ``iscrowd=1`` annotations from the dataset targets, so a metric that needs to score
    them the way pycocotools does reads them back from the annotation file through this function.

    :class:`CocoDetection` exposes its remapping as ``coco.label2cat``; inverting it recovers exactly the
    ``cat2label`` mapping that class hands to :class:`ConvertCoco`, since the two are built together from one source.
    Without a remapping the category ids are the labels, as in :class:`ConvertCoco`. A crowd whose category has no
    label is skipped: no prediction can carry that label, so the region could never ignore a detection.

    An annotation missing one of the fields read here is skipped with a warning rather than failing the first batch
    of the next validation epoch — silently dropping it would move mAP with no signal at all.

    Args:
        coco_api: A pycocotools-style ``COCO`` object (an ``anns`` mapping, plus an optional ``imgs`` mapping and an
            optional ``label2cat``).

    Returns:
        Crowd regions per image id; empty when there is no crowd annotation or ``coco_api`` has no ``anns`` mapping.

    Examples:
        >>> from types import SimpleNamespace
        >>> anns = {
        ...     1: {"image_id": 5, "category_id": 3, "bbox": [10, 20, 30, 40], "iscrowd": 1, "segmentation": None},
        ...     2: {"image_id": 5, "category_id": 3, "bbox": [0, 0, 1, 1], "iscrowd": 0},
        ...     3: {"image_id": 6, "category_id": 9, "bbox": [0, 0, 1, 1], "iscrowd": 1},
        ... }
        >>> crowd_regions_from_coco(SimpleNamespace(anns=anns, label2cat={0: 3}))
        {5: [CrowdRegion(label=0, box=(10.0, 20.0, 40.0, 60.0), segmentation=None)]}
    """
    annotations = getattr(coco_api, "anns", None)
    if not isinstance(annotations, Mapping):
        return {}
    images = getattr(coco_api, "imgs", None)
    label2cat = getattr(coco_api, "label2cat", None)
    cat2label = {int(cat): int(label) for label, cat in label2cat.items()} if isinstance(label2cat, Mapping) else None
    regions: dict[int, list[CrowdRegion]] = {}
    for annotation_id, annotation in annotations.items():
        if not annotation.get("iscrowd"):
            continue
        image_id = annotation.get("image_id")
        if image_id is None:
            logger.warning("Skipping crowd annotation %s: no 'image_id' to attach it to.", annotation_id)
            continue
        category_id = annotation.get("category_id")
        if category_id is None:
            logger.warning("Skipping crowd annotation of image_id %s: no 'category_id'.", image_id)
            continue
        category_id = int(category_id)
        if cat2label is not None and category_id not in cat2label:
            continue
        try:
            x, y, w, h = (float(value) for value in annotation["bbox"])
        except (KeyError, TypeError, ValueError):
            logger.warning("Skipping crowd annotation of image_id %s: 'bbox' is missing or not four numbers.", image_id)
            continue
        image_meta = images.get(int(image_id)) if isinstance(images, Mapping) else None
        image_meta = image_meta if isinstance(image_meta, Mapping) else {}
        regions.setdefault(int(image_id), []).append(
            CrowdRegion(
                label=category_id if cat2label is None else cat2label[category_id],
                box=(x, y, x + w, y + h),
                segmentation=_compressed_crowd_segmentation(
                    annotation.get("segmentation"), image_meta.get("height"), image_meta.get("width")
                ),
            )
        )
    return regions


class CocoDetection(torchvision.datasets.CocoDetection):  # type: ignore[misc]
    """COCO detection dataset with optional sparse-to-contiguous category ID remapping.

    Extends ``torchvision.datasets.CocoDetection`` with two additions:

    1. A pluggable transform pipeline (``transforms``) applied after the raw
       annotation conversion handled by :class:`ConvertCoco`.
    2. Optional remapping of sparse COCO category IDs to contiguous 0-based label
       indices via ``remap_category_ids``.

    COCO category IDs are sparse (1–90 with gaps such as 12, 26, 29 …).  When a model has only *N* output slots the IDs
    cannot be used directly as tensor indices — doing so causes out-of-bounds errors in the matcher and loss. Setting
    ``remap_category_ids=True`` builds a ``cat2label`` mapping from the annotation file so that IDs are remapped to the
    range ``[0, N)``.  The reverse ``label2cat`` mapping is attached to the underlying COCO API object so that
    :class:`~rfdetr.datasets.coco_eval.CocoEvaluator` can convert predicted label indices back to the original category
    IDs required by pycocotools.  Unannotated grouping categories — the synthetic root that Roboflow COCO exports
    prepend, for example — are excluded by :func:`filter_parent_categories` when ``include_keypoints=False``, so they
    do not consume an output slot; the keypoint path (:func:`_build_keypoint_cat2label`) keeps them.

    ``remap_category_ids`` should be ``True`` for Roboflow / custom datasets (via :func:`build_roboflow_from_coco`) and
    ``False`` (the default) when evaluating pretrained models that were trained with the convention that model output
    slot *k* corresponds directly to COCO category ID *k*.

    Args:
        img_folder: Path to the directory containing the dataset images.
        ann_file: Path to the COCO-format JSON annotation file.
        transforms: Transform pipeline applied to ``(image, target)`` pairs after
            annotation conversion.  ``None`` means no additional transforms.
        include_masks: If ``True``, decode polygon segmentation masks into binary
            tensors and include them in the target dict under the ``"masks"`` key.
        include_keypoints: If ``True``, parse COCO keypoints and include them in
            the target dict under the ``"keypoints"`` key.
        num_keypoints_per_class: Optional keypoint schema describing the number of
            keypoints per class. When provided, keypoints are padded/truncated to ``max(num_keypoints_per_class)``.
        remap_category_ids: If ``True``, build a ``cat2label`` mapping from the
            annotation file that remaps sparse category IDs to contiguous 0-based label indices.  The reverse mapping is
            stored as ``label2cat`` on both this object and the underlying COCO API object.  Defaults to ``False``.
        cat2label: Pre-built ``category_id`` → label-index mapping to adopt verbatim instead of deriving one from this
            split's own annotations.  Requires ``remap_category_ids=True`` and takes precedence over both the detection
            and the keypoint derivation.  :func:`build_roboflow_from_coco` passes the train split's mapping here so
            that validation and test splits share one label space (see :func:`_train_split_label_space`); ``None`` (the
            default) keeps the split-local derivation.
        draft_size: Smallest source extent the transform pipeline can consume without upscaling, used to enable
            JPEG DCT-domain downscaling during decode (see :meth:`_decode_image`).  ``None`` (the default) decodes at
            full resolution.  :func:`draft_size_for_transforms` derives the value from the pipeline's scales.
        max_image_pixels: Decompression-bomb limit for the images this dataset reads, used when it is higher than
            ``PIL.Image.MAX_IMAGE_PIXELS``, which is left unchanged.  ``None`` (the default) applies Pillow's limit.
        num_channels: Input channel count of the model the dataset feeds (``ModelConfig.num_channels``).  ``3`` (the
            default) loads RGB, ``1`` grayscale and ``4`` RGBA, for which every image must store a fourth channel.
        skip_unreadable: If ``True``, a failed image read is retried, and an image that stays unreadable is replaced
            by the next readable sample, image and annotations together, with an error naming the file logged (see
            :func:`~rfdetr.datasets.io_utils.read_image_or_substitute`).  ``False`` (the default) raises the decoder's
            ``OSError`` on the first failed read.  Only an ``OSError`` counts as unreadable: an image above the pixel
            limit (``PIL.Image.DecompressionBombError``) or one that cannot supply ``num_channels`` channels
            (``ValueError``) ends the run with or without this option.  Meant for training splits only: a substituted
            sample is a duplicate, which would distort evaluation.

    Raises:
        ValueError: If an annotation refers to an image ID absent from the split. Images without annotations are valid.
    """

    def __init__(
        self,
        img_folder: str | Path,
        ann_file: str | Path,
        transforms: Any | None,
        include_masks: bool = False,
        include_keypoints: bool = False,
        num_keypoints_per_class: list[int] | None = None,
        remap_category_ids: bool = False,
        cat2label: dict[int, int] | None = None,
        draft_size: int | None = None,
        max_image_pixels: int | None = None,
        num_channels: int = 3,
        skip_unreadable: bool = False,
    ) -> None:
        image_mode(num_channels)  # refuse a channel count image files cannot supply before reading annotations
        super().__init__(img_folder, ann_file)
        # pycocotools indexes by ID, silently keeping the last record. Only rescan large collections if an
        # index lost entries. The label mapping below can also collapse distinct keys such as 1 and "01".
        for collection, index in (
            ("images", self.coco.imgs),
            ("annotations", self.coco.anns),
            ("categories", self.coco.cats),
        ):
            records = self.coco.dataset.get(collection, [])
            if len(records) != len(index):
                _check_unique_ids((record["id"] for record in records), collection, ann_file)
        self._transforms = transforms
        self._draft_size = draft_size
        self._max_image_pixels = max_image_pixels
        self._num_channels = num_channels
        # Set once a sample's boxes fit its quarter-turned photo only as stored; later samples are then not checked.
        self._warned_stored_frame_labels = False
        # Only IDs in imgs are sampled. An unmatched annotation would never reach _load_target.
        _check_annotations_match_images(self.coco.imgToAnns, self.coco.imgs, ann_file)
        self._skip_unreadable = skip_unreadable
        self.include_masks = include_masks
        self.include_keypoints = include_keypoints
        if cat2label is not None and not remap_category_ids:
            raise ValueError(
                "cat2label was supplied but remap_category_ids is False, so the mapping would be ignored. "
                "Pass remap_category_ids=True to apply it, or drop cat2label to keep raw COCO category ids."
            )
        self.cat2label: dict[int, int] | None
        self.label2cat: dict[int, int] | None
        if remap_category_ids:
            # Mapping from original COCO category_id to contiguous label indices
            if cat2label is not None:
                # A nonnumeric grouping ID cannot alias an integer label in the inherited map.
                normalized_ids = (
                    category_id
                    for category in self.coco.cats.values()
                    if (category_id := _normalized_category_id(category)) is not None
                )
                _check_unique_ids(normalized_ids, "categories", ann_file)
                self.cat2label = dict(cat2label)
            elif include_keypoints:
                _check_unique_ids((int(cat_id) for cat_id in self.coco.cats), "categories", ann_file)
                self.cat2label = _build_keypoint_cat2label(self.coco, num_keypoints_per_class)
            else:
                annotated = {int(annotation["category_id"]) for annotation in self.coco.anns.values()}
                kept = filter_parent_categories(list(self.coco.cats.values()), annotated)
                self.cat2label = {int(category["id"]): label for label, category in enumerate(kept)}
                if len(self.cat2label) != len(kept):
                    _check_unique_ids((int(cat["id"]) for cat in kept), "categories", ann_file)
                dropped = sorted(set(self.coco.cats) - set(self.cat2label))
                if dropped:
                    logger.info(
                        "Skipping unannotated COCO grouping categories when assigning label indices: %s",
                        ", ".join(f"{cat_id} ({self.coco.cats[cat_id]['name']})" for cat_id in dropped),
                    )
            # Reverse mapping from contiguous label indices back to COCO category_id
            self.label2cat = {label: cat_id for cat_id, label in self.cat2label.items()}
            # Expose label-to-category mapping on the underlying COCO API object for evaluators
            self.coco.label2cat = self.label2cat
        else:
            self.cat2label = None
            self.label2cat = None
        self.prepare = ConvertCoco(
            include_masks=include_masks,
            include_keypoints=include_keypoints,
            cat2label=self.cat2label,
            num_keypoints_per_class=num_keypoints_per_class,
        )

    def _decode_image(self, image_id: int) -> tuple[Image.Image, tuple[float, float]]:
        """Decode one image through :func:`decode_pil_image`, drafting when ``draft_size`` is set.

        Used instead of ``torchvision.datasets.CocoDetection._load_image``, which this class no longer calls, and
        deliberately not named the same: it returns a decode scale alongside the image.

        Args:
            image_id: COCO image id.

        Returns:
            Decoded image (RGB unless ``num_channels`` says otherwise) and its horizontal/vertical decode scales, both
            ``1.0`` when the decoder did not reduce.
        """
        return decode_pil_image(
            self._image_path(image_id), self._draft_size, self._max_image_pixels, self._num_channels
        )

    def _image_path(self, image_id: int) -> Path:
        """Return the file of a COCO image id, under the dataset's image folder.

        Args:
            image_id: COCO image id.

        Returns:
            Path of the image file.
        """
        file_name: str = self.coco.loadImgs(image_id)[0]["file_name"]
        return Path(self.root) / file_name

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        if self._skip_unreadable:
            # Only the image read is retried and substituted; annotation and transform errors below still raise.
            idx, (img, (x_scale, y_scale)) = read_image_or_substitute(
                lambda index: self._decode_image(self.ids[index]),
                idx,
                len(self.ids),
                lambda index: self._image_path(self.ids[index]),
            )
            image_id = self.ids[idx]
        else:
            image_id = self.ids[idx]
            img, (x_scale, y_scale) = self._decode_image(image_id)
        annotations = self._load_target(image_id)
        if not self._warned_stored_frame_labels:
            path = self._image_path(image_id)
            # Checked at full resolution, where the boxes were drawn: a draft rounds each axis up on its own, which can
            # push a box on the stored edge past what the turned frame allows once it is scaled.
            full_size = (round(img.width / x_scale), round(img.height / y_scale))
            self._warned_stored_frame_labels = _warn_if_labels_follow_stored_pixels(
                path, annotations, full_size, label=str(path), max_image_pixels=self._max_image_pixels
            )
        if (x_scale, y_scale) != (1.0, 1.0):
            annotations = [scale_coco_annotation(annotation, x_scale, y_scale) for annotation in annotations]
        target = {"image_id": image_id, "annotations": annotations}
        img, target = self.prepare(img, target)
        if self._transforms is not None:
            # boxes are absolute [x_min, y_min, x_max, y_max]; conversion to
            # normalized [cx, cy, w, h] occurs inside Normalize
            img, target = self._transforms(img, target)
        return img, target


class ConvertCoco:
    """Convert a raw COCO annotation dict into model-ready tensors.

    Accepts the ``(image, target)`` pair produced by ``torchvision.datasets.CocoDetection`` and returns the same image
    alongside a target dict containing:

    - ``"boxes"`` – ``(N, 4)`` float32 tensor in absolute ``[x_min, y_min, x_max, y_max]`` format.
    - ``"labels"`` – ``(N,)`` int64 tensor of class indices.
    - ``"image_id"`` – scalar int64 tensor.
    - ``"area"`` – ``(N,)`` float32 tensor of annotation areas (used by COCO eval).
    - ``"iscrowd"`` – ``(N,)`` int64 tensor (0 = instance, 1 = crowd).
    - ``"masks"`` – ``(N, H, W)`` bool tensor of binary segmentation masks, only
      present when ``include_masks=True``.
    - ``"keypoints"`` – ``(N, K, 3)`` float32 tensor in COCO keypoint format,
      only present when ``include_keypoints=True``.

    Crowd annotations (``iscrowd=1``) and degenerate boxes (zero width or height after clamping to image boundaries) are
    filtered out. For ``CocoDetection`` and ``YoloDetection`` splits, ``COCOEvalCallback`` reads crowd regions back from
    the dataset's COCO API for validation and test mAP; webdataset shards have no COCO API, so their evaluation metrics
    still omit crowd regions.

    Args:
        include_masks: If ``True``, decode segmentation annotations (polygon or
            RLE format) into binary masks and include them in the returned target dict.
        cat2label: Optional mapping from COCO ``category_id`` values to contiguous
            0-based label indices.  When ``None`` (default) the raw ``category_id`` values are used as labels directly,
            which is correct for datasets whose IDs are already 0-indexed.  Pass a non-``None`` mapping for sparse
            COCO-style datasets (e.g. IDs 1–90 with gaps) so that labels stay within the model's output range.
        num_keypoints_per_class: Optional keypoint schema. When provided, keypoints
            are padded/truncated to ``max(num_keypoints_per_class)`` in each annotation.
    """

    def __init__(
        self,
        include_masks: bool = False,
        include_keypoints: bool = False,
        cat2label: dict[int, int] | None = None,
        num_keypoints_per_class: list[int] | None = None,
    ) -> None:
        self.include_masks = include_masks
        self.include_keypoints = include_keypoints
        self.cat2label = cat2label
        self.num_keypoints = max(num_keypoints_per_class, default=0) if num_keypoints_per_class is not None else 0

    def __call__(self, image: Image.Image, target: dict[str, Any]) -> tuple[Image.Image, dict[str, Any]]:
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.as_tensor([image_id])

        anno = target["annotations"]

        anno = [obj for obj in anno if "iscrowd" not in obj or obj["iscrowd"] == 0]

        box_values = [obj["bbox"] for obj in anno]
        # guard against no boxes via resizing
        boxes = torch.as_tensor(box_values, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        class_ids: list[int] = []
        cat2label = self.cat2label
        for obj in anno:
            category_id = obj["category_id"]
            if cat2label is not None:
                if category_id not in cat2label:
                    raise KeyError(
                        f"Unknown category_id {category_id} for image_id {target.get('image_id')} "
                        "encountered in annotations. Check that your category mapping matches the dataset."
                    )
                class_ids.append(cat2label[category_id])
            else:
                class_ids.append(category_id)
        classes = torch.as_tensor(class_ids, dtype=torch.int64)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]

        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        target["image_id"] = image_id

        # for conversion to coco api
        area = torch.as_tensor([obj["area"] for obj in anno], dtype=torch.float32)
        iscrowd = torch.as_tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno], dtype=torch.int64)
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        keypoint_keep: Tensor | None = None
        if self.include_keypoints:
            num_keypoints = self.num_keypoints
            if num_keypoints == 0:
                for obj in anno:
                    keypoints = obj.get("keypoints")
                    if keypoints is not None:
                        num_keypoints = len(keypoints) // 3
                        break

            keypoint_tensors: list[Tensor] = []
            for obj in anno:
                raw_keypoints = obj.get("keypoints")
                if raw_keypoints is None:
                    keypoint_tensors.append(torch.zeros((num_keypoints, 3), dtype=torch.float32))
                    continue

                # Taken as-is, with no +0.5 shift: keypoints are treated as continuous image coordinates, the same
                # convention as boxes, and the horizontal flip mirrors them as ``width - x``.
                keypoint_tensor = torch.as_tensor(raw_keypoints, dtype=torch.float32).reshape(-1, 3)
                if keypoint_tensor.shape[0] < num_keypoints:
                    padded = torch.zeros((num_keypoints, 3), dtype=torch.float32)
                    padded[: keypoint_tensor.shape[0]] = keypoint_tensor
                    keypoint_tensors.append(padded)
                    continue
                keypoint_tensors.append(keypoint_tensor[:num_keypoints])

            if len(keypoint_tensors) > 0:
                keypoints_out = torch.stack(keypoint_tensors, dim=0)
            else:
                keypoints_out = torch.zeros((0, num_keypoints, 3), dtype=torch.float32)
            target["keypoints"] = keypoints_out[keep]
            # Do NOT filter instances with all-invisible keypoints (v=0).
            # The keypoint loss already handles zero-visibility via valid_visibility
            # masking; filtering here silently removes box/class supervision for
            # occluded subjects and prevents training on valid person detections.

        # add segmentation masks if requested, otherwise ensure consistent key when include_masks=True
        if self.include_masks:
            # Build one mask per annotation unconditionally, not gated on whether any annotation
            # in the image has a segmentation key: convert_coco_poly_to_mask already falls back to
            # a zero mask per box-only annotation, so gating the whole build on any(...) is what
            # left an all-box-only image with (0, H, W) masks against K>0 kept boxes.
            segmentations = [obj.get("segmentation", []) for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)
            target["masks"] = masks[keep].bool()
            if keypoint_keep is not None:
                target["masks"] = target["masks"][keypoint_keep]

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        return image, target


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
                                for s in short_sides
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
        square: Whether to resize to exactly the target resolution instead of preserving the aspect ratio.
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
        square: Whether to resize to exactly the target resolution instead of preserving the aspect ratio.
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

    When *gpu_postprocess* is ``True``, both the Albumentations augmentation wrappers and the ``Normalize`` step are
    omitted from the ``"train"`` pipeline. The ``RFDETRDataModule`` then applies
    augmentation and normalization on the device in ``on_after_batch_transfer`` instead.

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
            * ``{}`` (empty dict) — disable all optional training augmentation
              including the default horizontal flip.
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
            (rotation, shear, perspective), which run on the CPU before the resize instead, since applying them on
            the GPU after the square resize would produce shapes no camera produces (roboflow/rf-detr#1769).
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
    """Create COCO transforms that resize every image to exactly the configured size, without keeping the aspect ratio.

    This function builds a torchvision-native transform pipeline for COCO images that resizes them to exactly the
    configured square side or ``(height, width)``, without keeping the aspect ratio. The configured size is used as
    given, not rounded to a multiple of 64 or of the model's block size. It supports multi-scale training and optional
    random resizing and cropping for the training split. Non-empty custom ``aug_config`` values continue to use the
    optional Albumentations path.

    When *gpu_postprocess* is ``True``, both CPU augmentation and the ``Normalize`` step are
    omitted from the ``"train"`` pipeline. The ``RFDETRDataModule`` then applies augmentation and normalization on the
    device in ``on_after_batch_transfer`` instead.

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
        aug_config: ``None`` for default torchvision augmentation, ``{}`` to drop the horizontal flip (the training
            resize still follows ``multi_scale`` and ``scale_jitter``), or a non-empty
            Albumentations augmentation config dictionary.  On the ``None`` default, ``RandomHorizontalFlip`` is
            further gated by ``keypoint_flip_pairs`` (see below).

            Note:
                ``aug_config`` has no effect on ``"val"``, ``"test"``, or ``"val_speed"``
                splits — augmentation is never applied outside of training.
        scale_jitter: If ``True`` (default), the training resize pipeline randomly picks between
            a direct resize (Option A) and a resize → crop → resize sequence (Option B) for scale
            variation.  Set to ``False`` to use Option A only — no random crop, annotations near
            image borders stay intact.
        gpu_postprocess: When ``True``, skip Albumentations augmentation wrappers and
            ``Normalize`` from the CPU pipeline.  The ``RFDETRDataModule`` then applies both augmentation and
            normalization on the GPU in ``on_after_batch_transfer`` — except the geometric ``aug_config`` entries
            (rotation, shear, perspective), which run on the CPU before the resize instead, since applying them on
            the GPU after the square resize would produce shapes no camera produces (roboflow/rf-detr#1769).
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


def build_coco(image_set: str, args: Any, resolution: _Resolution) -> CocoDetection:
    """Build a COCO dataset from an explicit configuration namespace.

    Direct callers must provide either ``dataset_dir`` or ``coco_path``, plus
    ``square_resize_div_64``, ``segmentation_head``, ``multi_scale``,
    ``expanded_scales``, ``patch_size``, and ``num_windows`` on ``args``. Keypoint, custom augmentation, scale-jitter,
    and augmentation-backend fields are optional.

    Args:
        image_set: COCO split identifier.
        args: Dataset, model, and transform configuration namespace.
        resolution: Target image resolution in pixels: a side length, or ``(height, width)``.

    Returns:
        The configured COCO dataset.

    Raises:
        AttributeError: If a required dataset or transform option is absent.
        FileNotFoundError: If the configured COCO root does not exist.
        KeyError: If ``image_set`` does not map to a supported COCO split.
    """
    root = Path(getattr(args, "dataset_dir", None) or args.coco_path)
    if not root.exists():
        logger.error(f"COCO path {root} does not exist")
        raise FileNotFoundError(f"COCO path {root} does not exist")
    multi_scale = MultiScale.from_value(args.multi_scale)

    # Detection dataset args may omit keypoint fields; default to the detection annotation path.
    has_keypoints = getattr(args, "use_grouppose_keypoints", False)
    mode = "person_keypoints" if has_keypoints else "instances"
    PATHS = {  # noqa: N806
        "train": (root / "train2017", root / "annotations" / f"{mode}_train2017.json"),
        "val": (root / "val2017", root / "annotations" / f"{mode}_val2017.json"),
        "test": (root / "test2017", root / "annotations" / "image_info_test-dev2017.json"),
    }

    img_folder, ann_file = PATHS[image_set.split("_", maxsplit=1)[0]]

    # Model-dependent pipeline options are mandatory for direct builder calls.
    square_resize_div_64 = args.square_resize_div_64
    include_masks = args.segmentation_head
    include_keypoints = has_keypoints
    num_keypoints_per_class = getattr(args, "num_keypoints_per_class", [])
    aug_config = getattr(args, "aug_config", None)
    scale_jitter = getattr(args, "scale_jitter", True)
    keypoint_flip_pairs = resolve_keypoint_flip_pairs(args, include_keypoints=include_keypoints)
    augmentation_backend = getattr(args, "augmentation_backend", "cpu")
    resolved_augmentation_backend = resolve_backend_for_build(augmentation_backend)
    # NOTE: `augmentation_backend == "auto"` never reaches here on the RFDETRDataModule path --
    # module_data.py's setup("fit") resolves "auto" to a concrete "cpu"/"kornia" sentinel before
    # calling build_dataset()/build_coco(). This branch only fires when build_coco() is called
    # directly with `args.augmentation_backend == "auto"` (a supported direct usage, since
    # build_coco is re-exported from rfdetr.datasets), bypassing the DataModule.
    if augmentation_backend == "auto" and resolved_augmentation_backend == AugmentationBackend.TV:
        logger.warning(
            "augmentation_backend='auto' resolved to torchvision because CUDA/Albumentations/kornia are "
            "unavailable; disabling GPU postprocess transforms and retaining CPU normalization."
        )
    gpu_postprocess = is_gpu_postprocess(resolved_augmentation_backend)
    skip_unreadable = image_set == "train" and bool(getattr(args, "skip_unreadable_images", False))
    draft_size = draft_size_for_transforms(
        image_set,
        resolution,
        multi_scale=multi_scale is not MultiScale.OFF,
        expanded_scales=args.expanded_scales,
        patch_size=args.patch_size,
        num_windows=args.num_windows,
        scale_jitter=scale_jitter,
        include_masks=include_masks,
    )

    if square_resize_div_64:
        logger.info(f"Building COCO {image_set} dataset with square resize at resolution {resolution}")
        dataset = CocoDetection(
            img_folder,
            ann_file,
            transforms=make_coco_transforms_square_div_64(
                image_set,
                resolution,
                multi_scale=multi_scale is not MultiScale.OFF,
                expanded_scales=args.expanded_scales,
                skip_random_resize=multi_scale is not MultiScale.PER_SAMPLE,
                patch_size=args.patch_size,
                num_windows=args.num_windows,
                aug_config=aug_config,
                scale_jitter=scale_jitter,
                gpu_postprocess=gpu_postprocess,
                uint8_transfer=getattr(args, "uint8_transfer", False),
                keypoint_flip_pairs=keypoint_flip_pairs,
            ),
            include_masks=include_masks,
            include_keypoints=include_keypoints,
            num_keypoints_per_class=num_keypoints_per_class,
            # NOTE: remap_category_ids and num_keypoints_per_class schema are coupled.
            # Active-first [17] maps keypoint categories to slot 0; changing either without
            # the other silently misaligns training supervision.
            remap_category_ids=include_keypoints,
            draft_size=draft_size,
            num_channels=getattr(args, "num_channels", 3),
            skip_unreadable=skip_unreadable,
        )
    else:
        logger.info(f"Building COCO {image_set} dataset at resolution {resolution}")
        dataset = CocoDetection(
            img_folder,
            ann_file,
            transforms=make_coco_transforms(
                image_set,
                resolution,
                multi_scale=multi_scale is not MultiScale.OFF,
                expanded_scales=args.expanded_scales,
                skip_random_resize=multi_scale is not MultiScale.PER_SAMPLE,
                patch_size=args.patch_size,
                num_windows=args.num_windows,
                aug_config=aug_config,
                scale_jitter=scale_jitter,
                gpu_postprocess=gpu_postprocess,
                uint8_transfer=getattr(args, "uint8_transfer", False),
                keypoint_flip_pairs=keypoint_flip_pairs,
            ),
            include_masks=include_masks,
            include_keypoints=include_keypoints,
            num_keypoints_per_class=num_keypoints_per_class,
            # NOTE: remap_category_ids and num_keypoints_per_class schema are coupled.
            # Active-first [17] maps keypoint categories to slot 0; changing either without
            # the other silently misaligns training supervision.
            remap_category_ids=include_keypoints,
            draft_size=draft_size,
            num_channels=getattr(args, "num_channels", 3),
            skip_unreadable=skip_unreadable,
        )
    return dataset


def build_roboflow_from_coco(image_set: str, args: Any, resolution: _Resolution) -> CocoDetection:
    """Build a Roboflow COCO-format dataset.

    This uses Roboflow's standard directory structure (train/valid/test folders with _annotations.coco.json).

    For detection and segmentation, evaluation reuses the train label mapping when available (see
    :func:`_train_split_label_space`) and warns if a shared ID has a different name. The shared mapping keeps label
    indices stable when annotation coverage of a grouping category differs across splits. If the training annotations
    are missing or unreadable, evaluation derives its own mapping. Keypoint datasets derive labels from their schema.

    Direct callers must provide ``dataset_dir``, ``square_resize_div_64``,
    ``segmentation_head``, ``multi_scale``, ``expanded_scales``,
    ``patch_size``, and ``num_windows`` on
    ``args``. Keypoint, custom augmentation, scale-jitter, and
    augmentation-backend fields are optional.

    Args:
        image_set: Roboflow split identifier.
        args: Dataset, model, and transform configuration namespace.
        resolution: Target image resolution in pixels: a side length, or ``(height, width)``.

    Returns:
        The configured Roboflow COCO-format dataset.

    Raises:
        AttributeError: If a required dataset or transform option is absent.
        FileNotFoundError: If the configured dataset root does not exist.
        KeyError: If ``image_set`` does not map to a supported Roboflow split.
    """
    root = Path(args.dataset_dir)
    if not root.exists():
        logger.error(f"Roboflow dataset path {root} does not exist")
        raise FileNotFoundError(f"Roboflow dataset path {root} does not exist")

    PATHS = {  # noqa: N806
        "train": (root / "train", root / "train" / "_annotations.coco.json"),
        "val": (root / "valid", root / "valid" / "_annotations.coco.json"),
        "test": (root / "test", root / "test" / "_annotations.coco.json"),
    }

    split = image_set.split("_", maxsplit=1)[0]
    img_folder, ann_file = PATHS[split]
    # Model-dependent pipeline options are mandatory for direct builder calls;
    # optional task/augmentation fields below retain documented safe defaults.
    square_resize_div_64 = args.square_resize_div_64
    include_masks = args.segmentation_head
    multi_scale = MultiScale.from_value(args.multi_scale)
    expanded_scales = args.expanded_scales
    patch_size = args.patch_size
    num_windows = args.num_windows
    # Roboflow detection exports omit keypoint schema/flip-pair fields; missing values mean detection-only.
    include_keypoints = getattr(args, "use_grouppose_keypoints", False)
    num_keypoints_per_class = getattr(args, "num_keypoints_per_class", [])
    keypoint_flip_pairs = resolve_keypoint_flip_pairs(args, include_keypoints=include_keypoints)
    aug_config = getattr(args, "aug_config", None)
    scale_jitter = getattr(args, "scale_jitter", True)
    resolved_augmentation_backend = resolve_backend_for_build(getattr(args, "augmentation_backend", "cpu"))
    gpu_postprocess = is_gpu_postprocess(resolved_augmentation_backend)
    # Label indices come from the train split alone: deriving them per split makes a category that is annotated in
    # train but not in valid shift every later label index of that split. The keypoint path maps categories onto
    # schema slots instead of annotation coverage, so it keeps its own derivation.
    cat2label, train_categories = (
        (None, []) if split == "train" or include_keypoints else _train_split_label_space(root)
    )
    skip_unreadable = image_set == "train" and bool(getattr(args, "skip_unreadable_images", False))
    draft_size = draft_size_for_transforms(
        image_set,
        resolution,
        multi_scale=multi_scale is not MultiScale.OFF,
        expanded_scales=expanded_scales,
        patch_size=patch_size,
        num_windows=num_windows,
        scale_jitter=scale_jitter,
        include_masks=include_masks,
    )

    if square_resize_div_64:
        logger.info(f"Building Roboflow {image_set} dataset with square resize at resolution {resolution}")
        dataset = CocoDetection(
            img_folder,
            ann_file,
            transforms=make_coco_transforms_square_div_64(
                image_set,
                resolution,
                multi_scale=multi_scale is not MultiScale.OFF,
                expanded_scales=expanded_scales,
                skip_random_resize=multi_scale is not MultiScale.PER_SAMPLE,
                patch_size=patch_size,
                num_windows=num_windows,
                aug_config=aug_config,
                scale_jitter=scale_jitter,
                gpu_postprocess=gpu_postprocess,
                uint8_transfer=getattr(args, "uint8_transfer", False),
                keypoint_flip_pairs=keypoint_flip_pairs,
            ),
            include_masks=include_masks,
            include_keypoints=include_keypoints,
            num_keypoints_per_class=num_keypoints_per_class,
            remap_category_ids=True,
            cat2label=cat2label,
            draft_size=draft_size,
            num_channels=getattr(args, "num_channels", 3),
            skip_unreadable=skip_unreadable,
        )
    else:
        logger.info(f"Building Roboflow {image_set} dataset at resolution {resolution}")
        dataset = CocoDetection(
            img_folder,
            ann_file,
            transforms=make_coco_transforms(
                image_set,
                resolution,
                multi_scale=multi_scale is not MultiScale.OFF,
                expanded_scales=expanded_scales,
                skip_random_resize=multi_scale is not MultiScale.PER_SAMPLE,
                patch_size=patch_size,
                num_windows=num_windows,
                aug_config=aug_config,
                scale_jitter=scale_jitter,
                gpu_postprocess=gpu_postprocess,
                uint8_transfer=getattr(args, "uint8_transfer", False),
                keypoint_flip_pairs=keypoint_flip_pairs,
            ),
            include_masks=include_masks,
            include_keypoints=include_keypoints,
            num_keypoints_per_class=num_keypoints_per_class,
            remap_category_ids=True,
            cat2label=cat2label,
            draft_size=draft_size,
            num_channels=getattr(args, "num_channels", 3),
            skip_unreadable=skip_unreadable,
        )
    if train_categories:
        _warn_on_category_name_mismatch(train_categories, dataset.coco.dataset.get("categories", []), split, cat2label)
    return dataset
