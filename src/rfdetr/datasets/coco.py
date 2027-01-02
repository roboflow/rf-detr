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
from collections.abc import Container, Hashable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
import torch.utils.data
import torchvision
from PIL import Image
from torch import Tensor

from rfdetr.config import AugmentationBackend, MultiScale, PathLikeStr
from rfdetr.datasets._aug_utils import resolve_keypoint_flip_pairs
from rfdetr.datasets._coco_transforms import (
    _Resolution,
)
from rfdetr.datasets._coco_transforms import (
    compute_multi_scale_scales as compute_multi_scale_scales,
)
from rfdetr.datasets._coco_transforms import (
    draft_size_for_transforms as draft_size_for_transforms,
)
from rfdetr.datasets._coco_transforms import (
    make_coco_transforms as make_coco_transforms,
)
from rfdetr.datasets._coco_transforms import (
    make_coco_transforms_square_div_64 as make_coco_transforms_square_div_64,
)
from rfdetr.datasets._pillow_worker import image_mode
from rfdetr.datasets.io_utils import (
    _warn_if_labels_follow_stored_pixels,
    decode_pil_image,
    read_image_or_substitute,
)
from rfdetr.datasets.kornia_transforms import (
    is_gpu_postprocess,
    resolve_backend_for_build,
)
from rfdetr.utilities.logger import get_logger

logger = get_logger()


def is_valid_coco_dataset(dataset_dir: str) -> bool:
    return (Path(dataset_dir) / "train" / "_annotations.coco.json").exists()


# Values a COCO export uses to say "this category has no parent".
_SUPERCATEGORY_PLACEHOLDERS: frozenset[str | None] = frozenset({"", "none", "null", None})


def _coco_annotation_path(
    dataset_dir: PathLikeStr, split: str, annotations: PathLikeStr | None = None, *, use_keypoints: bool = False
) -> Path:
    """Return the annotation file of the native COCO train or validation split.

    The dataset builder, the class count and the keypoint schema all take the path from here, so they read the same
    file.

    Args:
        dataset_dir: COCO dataset root.
        split: ``"train"`` or ``"val"``.
        annotations: ``TrainConfig.train_annotations`` or ``TrainConfig.val_annotations``. ``None`` gives the COCO
            2017 name.
        use_keypoints: Use the COCO 2017 name of the person-keypoint file instead of the instance one.

    Returns:
        The path, which is not checked for existence.

    Examples:
        >>> _coco_annotation_path("ds", "val").as_posix()
        'ds/annotations/instances_val2017.json'
        >>> _coco_annotation_path("ds", "val", "labels/val.json").as_posix()
        'ds/labels/val.json'
    """
    kind = "person_keypoints" if use_keypoints else "instances"
    return Path(dataset_dir) / (annotations or f"annotations/{kind}_{split}2017.json")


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


def _normalized_category_id(record: dict[str, Any], field: str = "id") -> int | None:
    """Return the integer category ID *record* holds under *field*, or ``None`` when it cannot be converted."""
    try:
        return int(record[field])
    except (KeyError, OverflowError, TypeError, ValueError):
        return None


def filter_parent_categories(
    categories: list[dict[str, Any]], annotated_ids: set[int] | None = None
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
        TypeError: If an ID is unhashable, such as a list, and no two other records share a key.
    """
    seen: set[Any] = set()
    unhashable_id: Any = None
    for record_id in ids:
        if not isinstance(record_id, Hashable):
            # Report it only after the scan, so it cannot hide a duplicate listed later.
            unhashable_id = record_id
            continue
        if record_id in seen:
            raise _DuplicateCocoIdError(f"Duplicate ID {record_id!r} in COCO {collection} in {ann_file}.")
        seen.add(record_id)
    if unhashable_id is not None:
        raise TypeError(f"Unhashable ID {unhashable_id!r} in COCO {collection} in {ann_file}.")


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
        ValueError: If an annotation's ``image_id`` is unhashable or not in *image_ids*.

    Examples:
        >>> _check_annotations_match_images([1, 1, 2], {1, 2}, "train.json")
        >>> _check_annotations_match_images([1, 99], {1}, "train.json")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        rfdetr.datasets.coco._UnmatchedCocoAnnotationError: train.json: annotation image_id 99 matches no image. ...
    """
    for image_id in annotation_image_ids:
        if not isinstance(image_id, Hashable) or image_id not in image_ids:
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
        with open(train_ann_file, encoding="utf-8-sig") as file:
            train_annotations = json.load(file)
        malformed_id_error: TypeError | None = None
        categories: list[dict[str, Any]] = []
        for category in train_annotations["categories"]:
            if isinstance(category, dict):
                categories.append(category)
            elif malformed_id_error is None:
                # Set aside, because reading an ID from it would end the checks below before they find a conflict.
                malformed_id_error = TypeError(f"categories entry {category!r} is not an object")
        # A filtered category can hide a duplicate, and duplicate annotations can keep a grouping category.
        # An unannotated grouping record may have no ID in the metadata used to derive this map.
        for collection, records in (
            ("categories", categories),
            ("annotations", train_annotations.get("annotations", [])),
            ("images", train_annotations.get("images", [])),
        ):
            try:
                _check_unique_ids((record["id"] for record in records if "id" in record), collection, train_ann_file)
            except TypeError as error:
                # A malformed collection must not trigger fallback before the other duplicate checks run.
                if malformed_id_error is None:
                    malformed_id_error = error
        # The train reader refuses these too; counting them could keep a grouping category only they annotate.
        _check_annotations_match_images(
            (annotation["image_id"] for annotation in train_annotations.get("annotations", [])),
            {image["id"] for image in train_annotations.get("images", []) if isinstance(image["id"], Hashable)},
            train_ann_file,
        )
        annotated_ids = {
            category_id
            for annotation in train_annotations.get("annotations", [])
            if (category_id := _normalized_category_id(annotation, "category_id")) is not None
        }
        kept = filter_parent_categories(categories, annotated_ids)
        # Before any malformed ID is reported, so it cannot hide two categories sharing one integer label key.
        valid_ids = (category_id for cat in kept if (category_id := _normalized_category_id(cat)) is not None)
        _check_unique_ids(valid_ids, "categories", train_ann_file)
        if malformed_id_error is not None:
            raise malformed_id_error
        annotated_category_ids(train_annotations)  # raises for the IDs skipped above
        category_ids = [int(category["id"]) for category in kept]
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
        for a missing, empty or non-container payload, or a polygon payload with no part of at least three points.

    Examples:
        >>> _compressed_crowd_segmentation(None, 4, 4) is None
        True
        >>> _compressed_crowd_segmentation([[0, 0, 2, 0, 2, 2]], None, None)
        [[0, 0, 2, 0, 2, 2]]
        >>> _compressed_crowd_segmentation({"counts": b"04", "size": [4, 4]}, 4, 4)
        {'counts': b'04', 'size': [4, 4]}
    """
    if not isinstance(segmentation, (list, dict)) or not segmentation:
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
    A caller that already has the forward ``cat2label`` map can supply it directly, including when several categories
    share one label. Without a remapping the category ids are the labels, as in :class:`ConvertCoco`. A crowd whose
    category has no label is skipped because no prediction can carry that label.

    An annotation missing one of the fields read here is skipped with a warning rather than failing the first batch
    of the next validation epoch — silently dropping it would move mAP with no signal at all.

    Args:
        coco_api: A pycocotools-style ``COCO`` object (an ``anns`` mapping, plus an optional ``imgs`` mapping and an
            optional ``cat2label`` or ``label2cat``).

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
    cat2label = getattr(coco_api, "cat2label", None)
    if not isinstance(cat2label, Mapping):
        label2cat = getattr(coco_api, "label2cat", None)
        cat2label = (
            {int(cat): int(label) for label, cat in label2cat.items()} if isinstance(label2cat, Mapping) else None
        )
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


def _load_coco_annotations(ann_file: str | Path) -> Any:
    """Read a COCO annotation file as UTF-8 into a ``pycocotools`` index.

    ``pycocotools.coco.COCO(path)`` opens the file with the locale encoding of the host. JSON is UTF-8, so on a host
    whose locale is not, such as a stock Windows install, a non-ASCII ``file_name`` or category name is decoded to
    the wrong characters or fails to decode at all. Reading the file here and indexing the parsed data gives the
    same index on every host. A leading byte order mark, which some Windows tools write, is skipped.

    Args:
        ann_file: Path to the COCO-format JSON annotation file.

    Returns:
        The ``pycocotools.coco.COCO`` index of the file.

    Raises:
        ValueError: If the root of the file is not a JSON object.
    """
    from pycocotools.coco import COCO

    with open(ann_file, encoding="utf-8-sig") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError(f"Expected COCO annotation root to be an object, got {type(dataset).__name__}: {ann_file}")
    coco = COCO()
    coco.dataset = dataset
    coco.createIndex()
    return coco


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
        # torchvision hands the path to pycocotools, which opens it with the locale encoding of the host.
        torchvision.datasets.VisionDataset.__init__(self, img_folder)
        self.coco = _load_coco_annotations(ann_file)
        self.ids = sorted(self.coco.imgs.keys())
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
                if include_keypoints:
                    unseen = {
                        int(annotation["category_id"]) for annotation in self.coco.anns.values()
                    } - cat2label.keys()
                    if unseen:
                        category_ids = ", ".join(str(category_id) for category_id in sorted(unseen))
                        raise ValueError(
                            f"{ann_file}: native COCO keypoint validation categories not present in training: "
                            f"{category_ids}"
                        )
                    # Keep training slot values, but evaluation can look up only categories declared by this split.
                    declared = {int(category_id) for category_id in self.coco.cats}
                    self.cat2label = {
                        category_id: slot for category_id, slot in cat2label.items() if category_id in declared
                    }
                else:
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
    filtered out. For validation and test metrics, ``COCOEvalCallback`` reads crowd regions back from the dataset's COCO
    API, or from the annotation sidecars of WebDataset shards.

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


def build_coco(image_set: str, args: Any, resolution: _Resolution) -> CocoDetection:
    """Build a COCO dataset from an explicit configuration namespace.

    Direct callers must provide either ``dataset_dir`` or ``coco_path``, plus
    ``square_resize_div_64``, ``segmentation_head``, ``multi_scale``,
    ``expanded_scales``, ``patch_size``, and ``num_windows`` on ``args``. Image folder, annotation file, keypoint,
    custom augmentation, scale-jitter, and augmentation-backend fields are optional.

    Args:
        image_set: COCO split identifier.
        args: Dataset, model, and transform configuration namespace.
        resolution: Target image resolution in pixels: a side length, or ``(height, width)``.

    Returns:
        The configured COCO dataset.

    Raises:
        AttributeError: If a required dataset or transform option is absent.
        FileNotFoundError: If the configured COCO root, or an image folder or annotation file set for this split, does
            not exist.
        KeyError: If ``image_set`` does not map to a supported COCO split.
    """
    root = Path(getattr(args, "dataset_dir", None) or args.coco_path)
    if not root.exists():
        logger.error(f"COCO path {root} does not exist")
        raise FileNotFoundError(f"COCO path {root} does not exist")
    multi_scale = MultiScale.from_value(args.multi_scale)

    # Detection dataset args may omit keypoint fields; default to the detection annotation path.
    has_keypoints = getattr(args, "use_grouppose_keypoints", False)
    train_annotations = _coco_annotation_path(
        root, "train", getattr(args, "train_annotations", None), use_keypoints=has_keypoints
    )
    val_annotations = _coco_annotation_path(
        root, "val", getattr(args, "val_annotations", None), use_keypoints=has_keypoints
    )
    PATHS = {  # noqa: N806
        "train": (root / (getattr(args, "train_image_dir", None) or "train2017"), train_annotations),
        "val": (root / (getattr(args, "val_image_dir", None) or "val2017"), val_annotations),
        "test": (root / "test2017", root / "annotations" / "image_info_test-dev2017.json"),
    }

    split = image_set.split("_", maxsplit=1)[0]
    img_folder, ann_file = PATHS[split]
    for field, path in ((f"{split}_image_dir", img_folder), (f"{split}_annotations", ann_file)):
        if getattr(args, field, None) and not path.exists():
            raise FileNotFoundError(f"{field} {path} does not exist")

    # Model-dependent pipeline options are mandatory for direct builder calls.
    square_resize_div_64 = args.square_resize_div_64
    include_masks = args.segmentation_head
    include_keypoints = has_keypoints
    num_keypoints_per_class = getattr(args, "num_keypoints_per_class", [])
    cat2label = None
    if include_keypoints and split == "val":
        cat2label = getattr(args, "_native_coco_keypoint_cat2label", None)
        if cat2label is None and train_annotations.is_file():
            # Standalone validation may run without building the training dataset first.
            train_coco = _load_coco_annotations(train_annotations)
            cat2label = _build_keypoint_cat2label(train_coco, num_keypoints_per_class)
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
            cat2label=cat2label,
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
            cat2label=cat2label,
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
