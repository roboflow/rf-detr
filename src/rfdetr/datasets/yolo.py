# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, TextIO

import numpy as np
import torch
import yaml

if TYPE_CHECKING:
    from supervision import Detections
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from torchvision.datasets import VisionDataset

from rfdetr.config import MultiScale
from rfdetr.datasets._aug_utils import resolve_keypoint_flip_pairs
from rfdetr.datasets._keypoint_schema import YoloKeypointSchema, infer_yolo_keypoint_schema
from rfdetr.datasets._pillow_worker import image_mode
from rfdetr.datasets._torchvision import Compose
from rfdetr.datasets._yolo_yaml import _extract_yolo_class_names_from_data, _load_yaml_mapping
from rfdetr.datasets.coco import (
    convert_coco_poly_to_mask,
    draft_size_for_transforms,
    make_coco_transforms,
    make_coco_transforms_square_div_64,
)
from rfdetr.datasets.io_utils import (
    _IMAGE_READ_ATTEMPTS,
    _IMAGE_READ_BACKOFF_SECONDS,
    _MAX_SUBSTITUTIONS,
    _is_process_resource_error,
    _KnownUnreadableImageError,
    decode_image,
    read_image_or_substitute,
    read_image_with_retries,
)
from rfdetr.datasets.kornia_transforms import is_gpu_postprocess, resolve_backend_for_build
from rfdetr.utilities.exif import exif_orientation, swaps_axes, swaps_axes_on_load
from rfdetr.utilities.logger import get_logger

__doctest_requires__ = {"_polygon_to_mask": ["pycocotools"]}

logger = get_logger()

REQUIRED_YOLO_YAML_FILES = ["data.yaml", "data.yml"]
_VALID_VAL_DIR_NAMES = ("valid", "val")
#: Deferred log records from split resolution: ``(level, message)`` pairs that the caller emits.
#: Resolution is consulted by several gates per training run, so a resolver that logged directly
#: repeated the same fallback message once per gate; returning the records lets the builder — the
#: one caller that acts on the resolved directories — report each fallback exactly once.
_ResolutionNotes = tuple[tuple[int, str], ...]
YOLO_IMAGE_EXTENSIONS = {".bmp", ".dng", ".jpg", ".jpeg", ".mpo", ".png", ".tif", ".tiff", ".webp"}
#: Seconds a single dataset build may spend pausing between retries of unreadable image headers, summed over all of
#: them.  Each header that stays unreadable costs about 1.5 s of pauses, so unreadable files scattered through a large
#: dataset, none of them enough in a row to end the build, would otherwise stall startup for as long as there are files.
#: Once the budget cannot pay for another full retry, each remaining header is read once, with no pause.
_BUILD_RETRY_BUDGET_SECONDS = 30.0


class YoloSplitUnavailableError(FileNotFoundError):
    """Signal that a requested YOLO split has no image directory to evaluate."""


def _parse_yolo_box(values: list[str]) -> NDArray[np.float32]:
    """Parse a YOLO center-width-height box into relative XYXY coordinates."""
    x_center, y_center, width, height = values
    return np.array(
        [
            float(x_center) - float(width) / 2,
            float(y_center) - float(height) / 2,
            float(x_center) + float(width) / 2,
            float(y_center) + float(height) / 2,
        ],
        dtype=np.float32,
    )


def _box_to_polygon(box: NDArray[np.float32]) -> NDArray[np.float32]:
    """Convert a relative XYXY box into a 4-corner polygon."""
    return np.array(
        [[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]],
        dtype=np.float32,
    )


def _parse_yolo_polygon(values: list[str]) -> NDArray[np.float32]:
    """Parse a flattened YOLO polygon into relative XY points."""
    return np.array(values, dtype=np.float32).reshape(-1, 2)


def _bounded_raster_polygon(polygon: NDArray[np.float32], resolution_wh: tuple[int, int]) -> list[float]:
    """Bound the contour sampled by pycocotools without moving edges inside the image."""
    extent = np.asarray(resolution_wh, dtype=np.float64)
    if np.all((polygon >= -extent) & (polygon <= 2 * extent)):
        return polygon.reshape(-1).tolist()

    # pycocotools samples along entire edges, including offscreen segments. Clip extreme coordinates one
    # image extent beyond each side so intersections and any connector edges stay outside the visible mask.
    # Exact intersections keep small frame offsets when endpoints are many orders of magnitude farther away.
    vertices = [[Fraction(coordinate) for coordinate in point] for point in polygon.tolist()]
    for axis, size in enumerate(resolution_wh):
        for boundary, inward in ((Fraction(-size), 1), (Fraction(2 * size), -1)):
            clipped: list[list[Fraction]] = []
            for start, end in zip(vertices[-1:] + vertices[:-1], vertices, strict=True):
                start_inside = inward * (start[axis] - boundary) >= 0
                end_inside = inward * (end[axis] - boundary) >= 0
                if start_inside != end_inside and boundary not in (start[axis], end[axis]):
                    other_axis = 1 - axis
                    position = (boundary - start[axis]) / (end[axis] - start[axis])
                    intersection = start.copy()
                    intersection[axis] = boundary
                    intersection[other_axis] += position * (end[other_axis] - start[other_axis])
                    clipped.append(intersection)
                if end_inside:
                    clipped.append(end)
            vertices = clipped
    return [float(coordinate) for vertex in vertices for coordinate in vertex]


def _polygon_to_mask(polygon: NDArray[np.float32], resolution_wh: tuple[int, int]) -> NDArray[np.bool_]:
    """Rasterize continuous polygon coordinates into a dense boolean mask.

    The COCO rasterizer fills columns 2 to 5 for a rectangle from x=2 to x=6. It uses the same sampling for
    identical pixel vertices in both formats. YOLO scales normalized coordinates in float32 and clips extreme
    contours outside the image to bound rasterization work.

    TODO: remove once supervision ships a direct CompactMask.from_polygon factory;
    at that point the dense intermediate array is no longer needed.

    Examples:
        >>> square = np.array([[2, 0], [6, 0], [6, 3], [2, 3]], dtype=np.float32)
        >>> int(_polygon_to_mask(square, (8, 6)).sum())
        12
    """
    width, height = resolution_wh
    vertices = _bounded_raster_polygon(polygon, resolution_wh)
    # Loading a YOLO sample builds a CPU NumPy mask even when training sets another default tensor device.
    with torch.device("cpu"):
        mask = convert_coco_poly_to_mask([[vertices]], height=height, width=width)[0]
    return mask.numpy().astype(bool)


def _polygons_to_masks(polygons: tuple[NDArray[np.float32], ...], resolution_wh: tuple[int, int]) -> NDArray[np.bool_]:
    """Rasterize per-instance polygons into an ``(N, H, W)`` boolean array.

    TODO: remove once supervision ships a direct CompactMask.from_polygon factory;
    at that point the dense intermediate array is no longer needed.
    """
    if len(polygons) == 0:
        width, height = resolution_wh
        return np.zeros((0, height, width), dtype=bool)
    return np.stack([_polygon_to_mask(polygon, resolution_wh) for polygon in polygons])


def _list_yolo_image_paths(images_directory_path: str) -> list[str]:
    """List YOLO image files in a stable order, leaving out hidden files.

    A hidden file such as ``._name.jpg``, the metadata macOS writes next to each file on exFAT and network drives, is
    not an image, and Ultralytics does not list it either.
    """
    return sorted(
        str(path)
        for path in Path(images_directory_path).iterdir()
        if not path.name.startswith(".") and path.is_file() and path.suffix.lower() in YOLO_IMAGE_EXTENSIONS
    )


def _extract_yolo_class_names(data_file: str) -> list[str]:
    """Read class names from a YOLO ``data.yaml`` file."""
    path = Path(data_file)
    data = _load_yaml_mapping(path)
    return _extract_yolo_class_names_from_data(data, path)


@dataclass(frozen=True)
class _LazyYoloSample:
    """Lightweight per-image YOLO metadata with polygons kept lazy until fetch time.

    Note: ``frozen=True`` prevents field *reassignment* but does NOT prevent
    in-place mutation of ``np.ndarray`` fields (e.g. ``sample.xyxy[0] = 999.0`` would silently succeed).  This is safe
    across DataLoader workers because each worker receives a pickled copy of the dataset.
    """

    image_path: str
    width: int
    height: int
    xyxy: NDArray[np.float32]
    class_id: NDArray[np.int64]
    polygons: tuple[NDArray[np.float32], ...]
    keypoints: NDArray[np.float32]
    # False when the image header could not be read while the dataset was built with ``skip_unreadable``: the labels
    # were validated but not kept (they need the image size), so the sample must be substituted, never returned.
    readable: bool = True

    def scaled_to(self, width: int, height: int) -> _LazyYoloSample:
        """Return the sample with its boxes and keypoints moved to an image decoded at another size.

        A reduced JPEG decode rounds each axis on its own, so x and y take separate factors. Polygons are not scaled:
        mask datasets are decoded at full size.

        Args:
            width: Width of the decoded image in pixels.
            height: Height of the decoded image in pixels.

        Returns:
            A scaled copy, or this sample when the size already matches.

        Examples:
            >>> sample = _LazyYoloSample(
            ...     "a.jpg", 8, 6, np.array([[2, 2, 6, 4]], np.float32), np.array([0]), (),
            ...     np.array([[[4, 2, 1]]], np.float32),
            ... )
            >>> half = sample.scaled_to(4, 3)
            >>> half.xyxy.tolist(), half.keypoints.tolist()
            ([[1.0, 1.0, 3.0, 2.0]], [[[2.0, 1.0, 1.0]]])
        """
        if (width, height) == (self.width, self.height):
            return self
        factors = np.array([width / self.width, height / self.height, 1.0], dtype=np.float32)
        return replace(
            self,
            width=width,
            height=height,
            xyxy=self.xyxy * factors[[0, 1, 0, 1]],
            keypoints=self.keypoints * factors,
        )

    def to_detections(self) -> Detections:
        """Materialize the current sample as a supervision ``Detections`` object."""
        from supervision import Detections

        if len(self.class_id) == 0:
            return Detections.empty()
        if len(self.polygons) == 0:
            # Detection-only path: no masks were computed, return bare boxes.
            return Detections(class_id=self.class_id, xyxy=self.xyxy)
        # TODO: once supervision v0.28 ships CompactMask, wrap the dense result:
        #   compact = sv.CompactMask.from_dense(mask, self.xyxy, (self.height, self.width))
        #   return Detections(..., mask=compact)
        # CompactMask stores crop-RLE instead of a full H×W bool array, reducing memory
        # at the detections level for large images with sparse objects.
        # Note: _polygon_to_mask / _polygons_to_masks remain required as the intermediate
        # rasterization step until supervision provides a direct from_polygon factory.
        mask = _polygons_to_masks(self.polygons, (self.width, self.height))
        return Detections(class_id=self.class_id, xyxy=self.xyxy, mask=mask)


class _LazyYoloDetectionDataset:
    """Lazy YOLO dataset that defers dense mask rasterization until ``__getitem__``."""

    def __init__(self, classes: list[str], samples: list[_LazyYoloSample]) -> None:
        self.classes = classes
        self._samples = samples
        #: Input channel count images are decoded for; ``YoloDetection`` sets it from its own ``num_channels``.
        self.num_channels = 3
        #: Smallest size JPEGs may be decoded at, or ``None`` for full size; ``YoloDetection`` sets it.
        self.draft_size: int | None = None

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> tuple[str, NDArray[np.uint8], Detections]:
        sample = self._samples[idx]
        try:
            rgb_image = self.read_image(idx)
        except (FileNotFoundError, OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Could not read image from path: {sample.image_path}") from exc
        return sample.image_path, rgb_image, self.sample_for(idx, rgb_image).to_detections()

    def read_image(self, idx: int) -> NDArray[np.uint8]:
        """Decode the RGB pixels of one sample, raising the decoder's own ``OSError`` when the file is unreadable.

        A sample whose header was unreadable when the dataset was built raises ``OSError`` without touching the file,
        because it carries no labels to pair with the pixels.  That error is the subclass
        :func:`~rfdetr.datasets.io_utils.read_image_with_retries` does not retry, since every read would fail.
        """
        sample = self._samples[idx]
        if not sample.readable:
            raise _KnownUnreadableImageError("image header was unreadable when the dataset was built")
        rgb_image, _ = decode_image(Path(sample.image_path), self.draft_size, self.num_channels)
        return rgb_image

    def sample_for(self, idx: int, rgb_image: NDArray[np.uint8]) -> _LazyYoloSample:
        """Return one sample with its labels in the pixel frame of ``rgb_image``, as :meth:`read_image` decoded it."""
        sample = self._samples[idx]
        if self.draft_size is None:
            return sample
        height, width = rgb_image.shape[:2]
        return sample.scaled_to(width, height)

    def get_image_info(self, idx: int) -> _LazyYoloSample:
        """Return lightweight metadata without loading pixels or dense masks."""
        return self._samples[idx]


def _parse_yolo_label_line(
    values: list[str],
    line_num: int,
    label_path: Path,
    num_classes: int,
    width: int,
    height: int,
    *,
    parse_polygons: bool = True,
) -> tuple[int, NDArray[np.float32], NDArray[np.float32] | None]:
    """Parse one YOLO label line and return ``(class_id, xyxy_px, polygon_px)``.

    Args:
        values: Whitespace-split fields from the label line.
        line_num: 1-based line number (for error messages).
        label_path: Path to the label file (for error messages).
        num_classes: Total number of classes in the dataset (used for range check).
        width: Image width in pixels.
        height: Image height in pixels.
        parse_polygons: When ``False`` the pixel-space polygon array is not
            computed or returned (``polygon_px`` will be ``None``).  Set to ``False`` on the detection-only path to
            avoid allocating polygon arrays that would immediately be discarded.

    Returns:
        Tuple of ``(class_id, xyxy_px, polygon_px)`` where coordinates are in pixel space.  ``polygon_px`` is ``None``
        when ``parse_polygons=False``.

    Raises:
        ValueError: If the line is malformed, the coordinates are non-finite, or the class ID is out of range.
    """
    if len(values) < 5:
        raise ValueError(
            f"Malformed label in {str(label_path)!r} at line {line_num}: "
            f"expected 5 (bbox) fields or ≥ 7 fields for polygons "
            f"(class_id + at least 3 (x, y) points), got {len(values)}."
        )
    if len(values) > 5 and len(values[1:]) % 2 != 0:
        raise ValueError(
            f"Malformed polygon in {str(label_path)!r} at line {line_num}: "
            f"polygon coordinates must be paired (x, y) values, "
            f"but got {len(values[1:])} coordinate values (odd count)."
        )
    try:
        cid = int(values[0])
    except ValueError as exc:
        raise ValueError(
            f"Label {str(label_path)!r} line {line_num}: invalid class ID {values[0]!r} (must be an integer)."
        ) from exc
    # num_classes equals len(class_names) which _extract_yolo_class_names guarantees
    # is a contiguous 0..N-1 range.  This assumption must remain consistent with the
    # class-name parser: accepting sparse keys there (e.g. {0: "cat", 2: "dog"} → 2
    # classes) would cause valid label files using the original IDs to be rejected here.
    if cid < 0 or cid >= num_classes:
        raise ValueError(
            f"Label {str(label_path)!r} line {line_num}: "
            f"class ID {cid} is out of range for dataset with {num_classes} classes "
            f"(valid range 0\u2013{num_classes - 1})."
        )
    # Report float32 conversion and scaling overflow with the source label location.
    with np.errstate(over="ignore", invalid="ignore"):
        if len(values) == 5:
            try:
                box = _parse_yolo_box(values[1:])
            except ValueError as exc:
                raise ValueError(
                    f"Malformed label in {str(label_path)!r} at line {line_num}: could not parse box values as floats."
                ) from exc
            # Skip polygon creation on the detection path — only the bbox is needed.
            polygon: NDArray[np.float32] | None = _box_to_polygon(box) if parse_polygons else None
        else:
            try:
                _raw_polygon = _parse_yolo_polygon(values[1:])
            except ValueError as exc:
                raise ValueError(
                    f"Malformed polygon in {str(label_path)!r} at line {line_num}: "
                    f"could not parse coordinate values as floats."
                ) from exc
            box = np.array(
                [
                    np.min(_raw_polygon[:, 0]),
                    np.min(_raw_polygon[:, 1]),
                    np.max(_raw_polygon[:, 0]),
                    np.max(_raw_polygon[:, 1]),
                ],
                dtype=np.float32,
            )
            # On the detection path, _raw_polygon was only needed for bbox extraction;
            # skip the pixel-space conversion to avoid a redundant allocation.
            polygon = _raw_polygon if parse_polygons else None
        xyxy_px = box * np.array([width, height, width, height], dtype=np.float32)
    # The polygon bounds also expose any non-finite vertex before clipping.
    if not np.isfinite(xyxy_px).all():
        raise ValueError(
            f"Malformed label in {str(label_path)!r} at line {line_num}: non-finite box or polygon coordinates."
        )
    if polygon is None:
        return cid, xyxy_px, None
    # Preserve edge intersections by giving the rasterizer the original pixel-space vertices.
    return cid, xyxy_px, polygon * np.array([width, height], dtype=np.float32)


def _parse_yolo_pose_label_line(
    values: list[str],
    line_num: int,
    label_path: Path,
    num_classes: int,
    width: int,
    height: int,
    *,
    num_keypoints: int,
    keypoint_dim: int,
) -> tuple[int, NDArray[np.float32], NDArray[np.float32]]:
    """Parse one Ultralytics YOLO pose row into pixel boxes and COCO-style keypoints."""
    expected_fields = 5 + num_keypoints * keypoint_dim
    if len(values) != expected_fields:
        hint = (
            " This looks like a detection-only label row (5 fields). "
            "Check whether the dataset mixes detection and pose annotations "
            "or whether the kpt_shape in data.yaml is correct."
            if len(values) == 5 and num_keypoints > 0
            else ""
        )
        raise ValueError(
            f"Malformed YOLO pose label in {str(label_path)!r} at line {line_num}: "
            f"expected {expected_fields} fields from kpt_shape=[{num_keypoints}, {keypoint_dim}], "
            f"got {len(values)}.{hint}"
        )

    cid, xyxy_px, _ = _parse_yolo_label_line(
        values[:5],
        line_num,
        label_path,
        num_classes,
        width,
        height,
        parse_polygons=False,
    )
    try:
        raw_keypoints = np.asarray(values[5:], dtype=np.float32).reshape(num_keypoints, keypoint_dim)
    except ValueError as exc:
        raise ValueError(
            f"Malformed YOLO pose label in {str(label_path)!r} at line {line_num}: "
            "could not parse keypoint values as floats."
        ) from exc

    if not np.isfinite(raw_keypoints).all():
        raise ValueError(f"Malformed YOLO pose label in {str(label_path)!r} at line {line_num}: non-finite keypoint.")
    xy = raw_keypoints[:, :2]

    keypoints = np.zeros((num_keypoints, 3), dtype=np.float32)
    if keypoint_dim == 3:
        # v is authoritative for absent/present; clamp OOB coords to image edge.
        visibility = raw_keypoints[:, 2]
        if np.any((visibility < 0.0) | (visibility > 2.0)):
            raise ValueError(
                f"Malformed YOLO pose label in {str(label_path)!r} at line {line_num}: "
                "keypoint visibility values must be in [0, 2]."
            )
        np.clip(xy, 0.0, 1.0, out=xy)
        keypoints[:, 2] = visibility
    else:
        # Ultralytics dim-2 format: absent keypoints are marked with negative
        # coordinates (any coord < 0 → absent).  Detect BEFORE clamping so that
        # a keypoint like (-0.1, 0.5) is not clamped to (0.0, 0.5) and
        # mistakenly treated as a present keypoint at the left image edge.
        absent_2d = (xy[:, 0] < 0.0) | (xy[:, 1] < 0.0)
        np.clip(xy, 0.0, 1.0, out=xy)
        # Zero coords for absent keypoints so the (0, 0) absent sentinel is set.
        xy[absent_2d, :] = 0.0
        present = ~((xy[:, 0] == 0.0) & (xy[:, 1] == 0.0))
        keypoints[present, 2] = 2.0

    keypoints[:, 0] = xy[:, 0] * float(width)
    keypoints[:, 1] = xy[:, 1] * float(height)

    absent = keypoints[:, 2] <= 0.0
    keypoints[absent, :2] = 0.0
    return cid, xyxy_px, keypoints


def _read_image_size(image_path: str) -> tuple[int, int]:
    """Return the upright ``(width, height)`` from an image header without decoding its pixels."""
    with Image.open(image_path) as image:
        width, height = image.size
        # YOLO coordinates are relative to the photo as shown upright, which is how decode_image returns it. Pillow
        # turns a TIFF itself, but swaps the size of one turned only by its XMP packet when it loads the pixels.
        if swaps_axes(exif_orientation(image)) or swaps_axes_on_load(image):
            width, height = height, width
    return width, height


def _read_image_size_as_oserror(image_path: str) -> tuple[int, int]:
    """Return the upright ``(width, height)`` of an image header, reporting a corrupt header as ``OSError``.

    Pillow raises a plain ``ValueError`` (for example ``Truncated pHYs chunk``) or ``SyntaxError`` from ``Image.open``
    for some corrupt files instead of the ``OSError`` it raises for a truncated or unidentifiable one.  A reader that
    keeps unreadable images as samples to substitute catches ``OSError`` only, so the other two are converted here.
    The default path, which raises on the first failure, uses :func:`_read_image_size` directly and keeps the decoder's
    own error.

    Args:
        image_path: Path of the image file.

    Returns:
        The upright ``(width, height)``.

    Raises:
        OSError: If the file cannot be read, or Pillow reports its header as corrupt, chained from that error.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = Path(tmp) / "image.png"
        ...     Image.new("RGB", (16, 12)).save(path)
        ...     _read_image_size_as_oserror(str(path))
        (16, 12)
    """
    try:
        return _read_image_size(image_path)
    except (ValueError, SyntaxError) as exc:
        raise OSError(f"corrupt image header: {exc}") from exc


def _retry_pause_seconds(failed_attempts: int) -> float:
    """Return the seconds :func:`~rfdetr.datasets.io_utils.read_image_with_retries` pauses after failed reads.

    The pause after attempt ``k`` is ``k`` times the backoff, and the last attempt is followed by none.

    Args:
        failed_attempts: Number of reads of one image that raised ``OSError``.

    Returns:
        The total pause in seconds.

    Examples:
        >>> _retry_pause_seconds(0)
        0.0
        >>> _retry_pause_seconds(1) == _IMAGE_READ_BACKOFF_SECONDS
        True
        >>> _retry_pause_seconds(_IMAGE_READ_ATTEMPTS) == _retry_pause_seconds(_IMAGE_READ_ATTEMPTS - 1)
        True
    """
    pauses = range(1, min(failed_attempts, _IMAGE_READ_ATTEMPTS - 1) + 1)
    return float(sum(_IMAGE_READ_BACKOFF_SECONDS * attempt for attempt in pauses))


class _BudgetedHeaderReader:
    """Read image headers with retries until their pauses add up to a total budget, then read each header once.

    Args:
        budget_seconds: Total seconds the retries of all headers read through this instance may pause.  A header is only
            retried while the budget can still pay for every pause of a full retry, so the sum never exceeds it.
    """

    def __init__(self, budget_seconds: float = _BUILD_RETRY_BUDGET_SECONDS) -> None:
        self._budget = budget_seconds
        self._remaining = budget_seconds
        self._exhausted_logged = False

    def __call__(self, image_path: str) -> tuple[int, int]:
        """Return the upright ``(width, height)`` of one image header.

        Args:
            image_path: Path of the image file.

        Returns:
            The upright ``(width, height)``.

        Raises:
            OSError: If the header is unreadable after its retries, or after its single read once the budget is spent.
        """
        if self._remaining < _retry_pause_seconds(_IMAGE_READ_ATTEMPTS):
            if not self._exhausted_logged:
                self._exhausted_logged = True
                logger.warning(
                    "The retry pauses of this dataset build used up their %.0f s budget. The remaining image headers "
                    "are read once each, without a retry, so one that fails from now on is not given a second chance.",
                    self._budget,
                )
            return _read_image_size_as_oserror(image_path)

        failed_attempts = 0

        def read() -> tuple[int, int]:
            nonlocal failed_attempts
            try:
                return _read_image_size_as_oserror(image_path)
            except OSError:
                failed_attempts += 1
                raise

        try:
            return read_image_with_retries(read, image_path)
        finally:
            self._remaining -= _retry_pause_seconds(failed_attempts)


def _raise_unreadable_run(run: Sequence[tuple[int, str, OSError]]) -> NoReturn:
    """Raise the error for a run of consecutive samples whose image headers were all unreadable at build time.

    The wording matches :func:`~rfdetr.datasets.io_utils.read_image_or_substitute`, which raises for the same run at
    the first read: a failure this widespread points at the dataset or its filesystem, not at one file.

    Args:
        run: The run in dataset order, as ``(sample index, image path, failure)`` triples; never empty.

    Raises:
        RuntimeError: Always, naming the first sample of the run and chained from its failure.

    Examples:
        >>> try:
        ...     _raise_unreadable_run([(4, "a.jpg", OSError("boom"))])
        ... except RuntimeError as exc:
        ...     print(str(exc).split(":")[0])
        1 consecutive samples were unreadable starting at sample 4 (a.jpg) while the dataset was built
    """
    first_index, first_path, first_failure = run[0]
    raise RuntimeError(
        f"{len(run)} consecutive samples were unreadable starting at sample {first_index} ({first_path}) while the "
        f"dataset was built: {first_failure}. The dataset or the filesystem holding it is broken, not a single file."
    ) from first_failure


def _label_file_key(handle: TextIO, name: str) -> tuple[int, int] | str:
    """Identify an open label file across hard links and case aliases.

    Args:
        handle: The open file from which the labels were read.
        name: Label filename within this split's single labels directory.

    Returns:
        Device and inode, or the filename if the filesystem cannot supply an identity.
    """
    try:
        info = os.fstat(handle.fileno())
    except OSError:
        return name
    return (info.st_dev, info.st_ino) if info.st_ino else name


def _build_yolo_samples(
    img_folder: str,
    lb_folder: str,
    data_file: str,
    *,
    include_polygons: bool,
    include_keypoints: bool = False,
    keypoint_schema: YoloKeypointSchema | None = None,
    skip_unreadable: bool = False,
) -> tuple[list[str], list[_LazyYoloSample]]:
    """Build the class list and sample list shared by both YOLO builder functions.

    Iterates over every image in ``img_folder``, reads image dimensions via PIL (header-only, no full decode), and
    parses the matching ``.txt`` label file when present.  Images without a label file are included as *background*
    samples with empty detections.

    Args:
        img_folder: Path to the directory containing images.
        lb_folder: Path to the directory containing YOLO ``.txt`` label files.
        data_file: Path to the ``data.yaml`` / ``data.yml`` file with class names.
        include_polygons: When ``True`` polygon coordinates are stored in each
            :class:`_LazyYoloSample` (segmentation path).  When ``False`` polygon coordinates returned by
            :func:`_parse_yolo_label_line` are discarded and ``polygons=()`` is stored instead (detection-only path).
            Mutually exclusive with ``include_keypoints``.
        include_keypoints: When ``True`` keypoint coordinates are stored in each :class:`_LazyYoloSample` (pose path).
            Mutually exclusive with ``include_polygons``; raises :class:`ValueError` when both are ``True``.
        keypoint_schema: Keypoint schema describing class names, per-class keypoint counts, OKS sigmas, keypoint names,
            flip index, and keypoint dimensionality.  When ``None`` and ``include_keypoints=True`` the schema is
            auto-inferred from ``data_file`` via :func:`infer_yolo_keypoint_schema`.
        skip_unreadable: When ``True`` a failed header read is retried, until the pauses of all retries in this build
            add up to ``_BUILD_RETRY_BUDGET_SECONDS``; each header read after that is read once, with no retry.  An
            image whose header stays unreadable is kept as a sample marked ``readable=False`` with no labels, instead of
            raising.  Its label file is still parsed, so a malformed one raises.  More than ``_MAX_SUBSTITUTIONS`` such
            images in a row, counting on from the last sample to the first as a read-time substitution does, or every
            image of a dataset too small to have that many, raises :class:`RuntimeError` instead.  A header read that
            fails because this process ran out of file descriptors, memory or processes is retried the same way, but
            then raises its ``OSError``: the file is no less readable, so its sample is not marked.

    Returns:
        A ``(classes, samples)`` tuple where ``classes`` is the ordered list of class names and ``samples`` is a list of
        :class:`_LazyYoloSample` objects.

    Raises:
        ValueError: If a label file is malformed, or both ``include_polygons`` and ``include_keypoints`` are ``True``.
        RuntimeError: If ``skip_unreadable`` is ``True`` and the image headers are unreadable for the whole dataset or
            for more than ``_MAX_SUBSTITUTIONS`` consecutive samples, a run that ends the dataset and continues from
            its first sample included: the dataset or its filesystem is broken, and the run would only fail at its
            first read.
        OSError: If ``skip_unreadable`` is ``True`` and a header read still fails after its retries because this
            process ran out of a resource (see :func:`~rfdetr.datasets.io_utils._is_process_resource_error`).

    Examples:
        >>> # Used internally by _build_lazy_yolo_detection_dataset and
        >>> # _build_lazy_yolo_segmentation_dataset — not part of the public API.
        >>> pass
    """
    if include_polygons and include_keypoints:
        raise ValueError("YOLO segmentation masks and keypoints cannot be loaded at the same time.")
    if include_keypoints:
        keypoint_schema = keypoint_schema or infer_yolo_keypoint_schema(data_file)
        classes = keypoint_schema.class_names
        num_keypoints = max(keypoint_schema.num_keypoints_per_class, default=0)
        keypoint_dim = keypoint_schema.keypoint_dim
    else:
        classes = _extract_yolo_class_names(data_file)
        num_keypoints = 0
        keypoint_dim = 0
    samples: list[_LazyYoloSample] = []
    # Remember the first key for each filename even if the filesystem only sometimes provides an inode.
    label_keys: dict[str, tuple[int, int] | str] = {}
    # A None owner means this file has already been reported.
    label_owners: dict[tuple[int, int] | str, str | None] = {}
    # The unreadable headers met in a row, as (sample index, image path, failure): each costs a full retry, so a run
    # longer than the substitutions ``read_image_or_substitute`` would try ends the build instead of stalling it.
    unreadable_run: list[tuple[int, str, OSError]] = []
    # The run that began at the first sample, saved when the first readable header ends it (``None`` until then). A
    # read-time substitution wraps around the end of the dataset, so a run at the end continues into it.
    leading_run: list[tuple[int, str, OSError]] | None = None
    # Retries every unreadable header until their total pause reaches a budget, so unreadable files scattered through a
    # large dataset, which no run bound catches, cannot stall the build either.
    header_reader = _BudgetedHeaderReader()

    for image_path in _list_yolo_image_paths(img_folder):
        label_path = Path(lb_folder) / f"{Path(image_path).stem}.txt"
        readable = True
        if skip_unreadable:
            try:
                width, height = header_reader(image_path)
            except OSError as exc:
                if _is_process_resource_error(exc):
                    # This process ran out of file descriptors, memory or processes, which says nothing about the file:
                    # marking it unreadable would replace a healthy image for the whole run, so the build ends instead,
                    # as a read during training does.
                    raise
                # Keep the sample so indices and the dataset length do not change; its labels are still parsed below,
                # against a nominal size, so that a malformed label file raises as it would for a readable image.
                logger.error(
                    "Image %s (sample %d) has an unreadable header: %s. It will be substituted when it is requested.",
                    image_path,
                    len(samples),
                    exc,
                )
                readable, width, height = False, 1, 1
                unreadable_run.append((len(samples), image_path, exc))
                if len(unreadable_run) > _MAX_SUBSTITUTIONS:
                    _raise_unreadable_run(unreadable_run)
            else:
                if leading_run is None:
                    leading_run = list(unreadable_run)
                unreadable_run.clear()
        else:
            width, height = _read_image_size(image_path)

        xyxy: list[NDArray[np.float32]] = []
        class_id: list[int] = []
        polygons: list[NDArray[np.float32]] = []
        keypoints: list[NDArray[np.float32]] = []
        if label_path.exists():
            with label_path.open(encoding="utf-8") as handle:
                for line_num, line in enumerate(handle, start=1):
                    # Strip a complete leading marker while keeping strict decoding for truncated markers.
                    if line_num == 1:
                        line = line.removeprefix("\ufeff")
                    values = line.split()
                    if not values:
                        continue
                    if include_keypoints:
                        cid, xyxy_px, keypoints_px = _parse_yolo_pose_label_line(
                            values=values,
                            line_num=line_num,
                            label_path=label_path,
                            num_classes=len(classes),
                            width=width,
                            height=height,
                            num_keypoints=num_keypoints,
                            keypoint_dim=keypoint_dim,
                        )
                        polygon_px = None
                        keypoints.append(keypoints_px)
                    else:
                        cid, xyxy_px, polygon_px = _parse_yolo_label_line(
                            values=values,
                            line_num=line_num,
                            label_path=label_path,
                            num_classes=len(classes),
                            width=width,
                            height=height,
                            parse_polygons=include_polygons,
                        )
                    class_id.append(cid)
                    xyxy.append(xyxy_px)
                    if include_polygons and polygon_px is not None:
                        polygons.append(polygon_px)

                if readable and class_id:
                    name = label_path.name
                    if name not in label_keys:
                        label_keys[name] = _label_file_key(handle, name)
                    key = label_keys[name]
                    first_image = label_owners.setdefault(key, image_path)
                    if first_image is not None and first_image != image_path:
                        logger.warning(
                            "YOLO label file %s is shared by %s and %s. Both images will use its annotations. "
                            "Use distinct image stems and label files if this is unintended.",
                            label_path,
                            first_image,
                            image_path,
                        )
                        label_owners[key] = None

        if not readable:
            xyxy, class_id, polygons, keypoints = [], [], [], []
        samples.append(
            _LazyYoloSample(
                image_path=image_path,
                width=width,
                height=height,
                xyxy=np.array(xyxy, dtype=np.float32).reshape(-1, 4),
                class_id=np.array(class_id, dtype=np.int64),
                polygons=tuple(polygons),
                keypoints=(
                    np.stack(keypoints).astype(np.float32, copy=False)
                    if keypoints
                    else np.zeros((0, num_keypoints, 3), dtype=np.float32)
                ),
                readable=readable,
            )
        )

    if samples and len(unreadable_run) == len(samples):
        # Too few samples for the run bound above to trip, yet none is readable: the dataset is as broken as one that
        # tripped it, and would otherwise build and fail only at its first read.
        _raise_unreadable_run(unreadable_run)
    if leading_run is not None and len(unreadable_run) + len(leading_run) > _MAX_SUBSTITUTIONS:
        # Neither run tripped the bound above, but a read-time substitution wraps around the end of the dataset, so the
        # trailing run and the leading one are one run for the first sample of the trailing one: it would find
        # ``_MAX_SUBSTITUTIONS`` unreadable candidates and raise in the middle of an epoch.
        _raise_unreadable_run(unreadable_run + leading_run)

    # Each failure above logged its own error; this one line adds what none of them says: how many samples were
    # frozen, and that they stay that way for the run. ``unreadable_run`` only holds the last run, so count the samples.
    num_unreadable = sum(not sample.readable for sample in samples)
    if num_unreadable:
        logger.warning(
            "%d of %d samples had an unreadable image header while the dataset was built. They stay substituted for "
            "the rest of the run, even if their files become readable later, because their labels were not kept.",
            num_unreadable,
            len(samples),
        )

    return classes, samples


def _build_lazy_yolo_detection_dataset(
    img_folder: str, lb_folder: str, data_file: str, skip_unreadable: bool = False
) -> _LazyYoloDetectionDataset:
    """Build a YOLO detection dataset that stores bounding boxes lazily.

    Unlike :func:`_build_lazy_yolo_segmentation_dataset`, this function does not store polygon coordinates or dense
    masks — only ``xyxy`` boxes are retained, keeping peak memory proportional to the number of annotations.

    Images without a matching ``.txt`` label file are included as *background* samples with empty detections, so
    datasets that mix labelled and unlabelled images are handled correctly.

    Args:
        img_folder: Path to the directory containing images.
        lb_folder: Path to the directory containing YOLO ``.txt`` label files.
        data_file: Path to the ``data.yaml`` / ``data.yml`` file with class names.
        skip_unreadable: Keep an image whose header is unreadable as a sample to substitute, instead of raising.

    Returns:
        A :class:`_LazyYoloDetectionDataset` whose ``__getitem__`` loads pixel data on demand and returns
        ``sv.Detections`` without mask information.
    """
    classes, samples = _build_yolo_samples(
        img_folder, lb_folder, data_file, include_polygons=False, skip_unreadable=skip_unreadable
    )
    return _LazyYoloDetectionDataset(classes=classes, samples=samples)


def _build_lazy_yolo_segmentation_dataset(
    img_folder: str, lb_folder: str, data_file: str, skip_unreadable: bool = False
) -> _LazyYoloDetectionDataset:
    """Build a YOLO dataset that stores polygons and rasterizes masks on demand.

    Args:
        img_folder: Path to the directory containing images.
        lb_folder: Path to the directory containing YOLO ``.txt`` label files.
        data_file: Path to the ``data.yaml`` / ``data.yml`` file with class names.
        skip_unreadable: Keep an image whose header is unreadable as a sample to substitute, instead of raising.

    Returns:
        A :class:`_LazyYoloDetectionDataset` whose ``__getitem__`` loads pixel data on demand and rasterizes polygon
        masks into dense boolean tensors.
    """
    classes, samples = _build_yolo_samples(
        img_folder, lb_folder, data_file, include_polygons=True, skip_unreadable=skip_unreadable
    )
    return _LazyYoloDetectionDataset(classes=classes, samples=samples)


def _build_lazy_yolo_keypoint_dataset(
    img_folder: str, lb_folder: str, data_file: str, keypoint_schema: YoloKeypointSchema, skip_unreadable: bool = False
) -> _LazyYoloDetectionDataset:
    """Build a YOLO pose dataset that stores keypoints without dense masks."""
    classes, samples = _build_yolo_samples(
        img_folder,
        lb_folder,
        data_file,
        include_polygons=False,
        include_keypoints=True,
        keypoint_schema=keypoint_schema,
        skip_unreadable=skip_unreadable,
    )
    return _LazyYoloDetectionDataset(classes=classes, samples=samples)


def _build_coco_api_from_samples(
    classes: list[str], dataset: Any, keypoint_schema: YoloKeypointSchema | None = None
) -> Any:
    """Build an in-memory ``pycocotools.COCO`` object from YOLO lazy samples.

    Args:
        classes: Ordered class names where index is the YOLO class ID.
        dataset: Lazy YOLO backend exposing ``__len__`` and either ``get_image_info(idx)`` or ``__getitem__(idx)``.

    Returns:
        Initialized ``pycocotools.COCO`` object with ``dataset`` and indexes.
    """
    from pycocotools.coco import COCO

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    categories: list[dict[str, Any]] = []
    for idx, class_name in enumerate(classes):
        category = {"id": idx, "name": class_name, "supercategory": "none"}
        if keypoint_schema is not None:
            category["keypoints"] = list(keypoint_schema.keypoint_names)
            category["skeleton"] = []
        categories.append(category)

    use_lazy_path = hasattr(dataset, "get_image_info")
    ann_id = 0
    for img_id in range(len(dataset)):
        if use_lazy_path:
            sample = dataset.get_image_info(img_id)
            image_path = sample.image_path
            height, width = sample.height, sample.width
            xyxy = sample.xyxy
            class_id = sample.class_id
            has_masks = len(sample.polygons) > 0
            keypoints = sample.keypoints
        else:
            image_path, image_array, detections = dataset[img_id]
            height, width = image_array.shape[:2]
            xyxy = detections.xyxy
            class_id = detections.class_id
            has_masks = detections.mask is not None
            keypoints = np.zeros((len(xyxy), 0, 3), dtype=np.float32)

        images.append({"id": img_id, "file_name": str(image_path), "height": int(height), "width": int(width)})

        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            bbox_x, bbox_y = float(x1), float(y1)
            bbox_w, bbox_h = float(x2 - x1), float(y2 - y1)
            ann = {
                "id": ann_id,
                "image_id": img_id,
                "category_id": int(class_id[i]),
                "bbox": [bbox_x, bbox_y, bbox_w, bbox_h],
                "area": float(bbox_w * bbox_h),
                "iscrowd": 0,
            }
            if has_masks:
                # Keep bbox evaluation compatible without eager mask encoding at init.
                ann["segmentation"] = []
            if keypoint_schema is not None:
                keypoints_i = keypoints[i] if i < len(keypoints) else np.zeros((0, 3), dtype=np.float32)
                ann["keypoints"] = keypoints_i.reshape(-1).astype(float).tolist()
                ann["num_keypoints"] = int(np.count_nonzero(keypoints_i[:, 2] > 0))
            annotations.append(ann)
            ann_id += 1

    coco_dataset = {
        "info": {"description": "RF-DETR YOLO dataset"},
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    coco = COCO()
    coco.dataset = coco_dataset
    coco.createIndex()
    return coco


def find_yolo_data_file(dataset_dir: str | Path, default: Path | None = None) -> Path | None:
    """Return the YOLO data file of a dataset root.

    The names in :data:`REQUIRED_YOLO_YAML_FILES` are probed in order, so ``data.yaml``
    wins over ``data.yml`` when a root holds both.

    Args:
        dataset_dir: Dataset root that may contain ``data.yaml`` or ``data.yml``.
        default: Returned when the root holds neither name. Callers that only need to know
            whether a YOLO config exists leave it ``None``; a caller that must name a path
            in an error message passes a concrete one.

    Returns:
        The first existing data file, or *default* when the root holds none.

    Examples:
        >>> find_yolo_data_file("/missing") is None
        True
    """
    root = Path(dataset_dir)
    for filename in REQUIRED_YOLO_YAML_FILES:
        data_file = root / filename
        if data_file.exists():
            return data_file
    return default


def find_yolo_train_images(dataset_dir: str | Path) -> Path | None:
    """Return the training image directory of a YOLO dataset root.

    Format detection asks only whether a root ships YOLO training images. This is the supported
    entry point for that question: it keeps the split-resolution rules — a YAML ``train:`` path,
    the ``path:`` base, and the Roboflow directory convention — inside this module, so a caller
    does not import the resolver to ask.

    Labels are not required. A declared training directory with no derivable ``labels`` sibling
    still identifies the dataset as YOLO, matching the legacy ``train/images`` rule and keeping
    background-only and not-yet-labelled datasets — which the loader reads — detectable.
    Building a split still needs labels; see :func:`_resolve_yolo_split_dirs`.

    Args:
        dataset_dir: Dataset root that may contain ``data.yaml`` or ``data.yml``.

    Returns:
        The training image directory, or ``None`` when the root holds no YOLO data file or no
        training image directory resolves from it.

    Examples:
        >>> find_yolo_train_images("/missing") is None
        True
    """
    root = Path(dataset_dir)
    data_file = find_yolo_data_file(root)
    if data_file is None:
        return None
    resolved, notes = _resolve_split_from_yaml(root, data_file, "train")
    # Detection runs before anything is built, so every rejection is reported at debug level
    # only: the builder emits the same records at their own level once it commits to a split.
    for _, note_message in notes:
        logger.debug(note_message)
    if resolved is not None:
        return resolved[0]
    try:
        declared, _ = _declared_split_images(root, data_file, "train")
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        declared = None  # an unreadable data file cannot declare images; try the convention
    if declared is not None:
        nested_images = declared / "images"
        return nested_images if nested_images.is_dir() else declared
    images_dir, _ = _resolve_yolo_split_dirs(root, data_file, "train")
    return images_dir if _usable_split_dir(images_dir, root) else None


def is_valid_yolo_dataset(dataset_dir: str) -> bool:
    """Check for a YOLO YAML file and resolvable training and validation directories.

    Image and label directories follow :func:`_resolve_yolo_split_dirs`, including
    YAML split paths and the Roboflow filesystem fallback. The test split is optional.

    Args:
        dataset_dir: Path to the dataset root containing ``data.yaml`` or ``data.yml``.

    Returns:
        ``True`` if the directory satisfies all YOLO format requirements,
        ``False`` otherwise.
    """
    root = Path(dataset_dir)
    data_file = find_yolo_data_file(root)
    if data_file is None:
        return False
    return all(
        _usable_split_dir(directory, root)
        for split in ("train", "val")
        for directory in _resolve_yolo_split_dirs(root, data_file, split)
    )


def _within_root(candidate: Path, root: Path) -> bool:
    """Report whether *candidate* stays inside *root* once symlinks are followed.

    The check is total: an unresolvable candidate counts as outside *root* rather than
    propagating out of the caller, because every caller uses it to choose between a
    declared path and the filesystem fallback.

    Args:
        candidate: Path to test. It need not exist.
        root: Dataset root that must contain *candidate*.

    Returns:
        ``True`` when the resolved candidate is *root* itself or lives under it.

    Examples:
        >>> _within_root(Path("/data/ds/train/images"), Path("/data/ds"))
        True
        >>> _within_root(Path("/data/other/images"), Path("/data/ds"))
        False
    """
    try:
        candidate.resolve().relative_to(root.resolve())
    except ValueError:
        return False  # resolved candidate lies outside root
    except (OSError, RuntimeError):
        # A symlink loop raises RuntimeError from resolve() up to Python 3.12 and OSError
        # on some platforms; either way the candidate is unusable, not a reason to crash.
        return False
    return True


def _usable_split_dir(candidate: Path, root: Path) -> bool:
    """Report whether *candidate* is a directory this dataset may read.

    Applies containment to whatever resolution returned, so a conventional ``train/images``
    symlinked out of the dataset root is refused exactly like a YAML declaration pointing
    there. Resolving both sides leaves a dataset whose whole root is a symlink untouched.

    Args:
        candidate: Resolved split directory.
        root: Dataset root that must contain it.

    Returns:
        ``True`` when *candidate* is an existing directory inside *root*.
    """
    return candidate.is_dir() and _within_root(candidate, root)


def _declared_split_path(root: Path, data_file: Path, split: str) -> tuple[Path | None, _ResolutionNotes]:
    """Join the image path a YAML declares for ``split`` onto its ``path:`` base, without checking it.

    Raises:
        OSError: File I/O failure reading ``data_file``.
        ValueError: Unexpected value type inside the YAML mapping.
        TypeError: Unexpected type inside the YAML mapping.
        yaml.YAMLError: Malformed YAML content.

    Args:
        root: Dataset root directory.
        data_file: Path to ``data.yaml`` or ``data.yml``.
        split: One of ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        ``(declared_path, notes)``, or ``(None, ())`` when the YAML declares nothing for the split. The path may lie
        outside *root* or not exist.
    """
    data = _load_yaml_mapping(data_file, check_names=False)
    declared_base = data.get("path")
    base_notes: _ResolutionNotes = ()
    if declared_base:
        yaml_base = Path(declared_base)
        if not yaml_base.is_absolute():
            # A relative ``path:`` is declared against the dataset root. Only a declared base is
            # joined onto the root — joining the root onto itself doubled a relative root.
            joined_base = root / yaml_base
            if joined_base.is_dir():
                yaml_base = joined_base
            else:
                # Ultralytics resolves a relative ``path:`` against its datasets directory, whose
                # default is the YAML file's own directory. A stock ``coco8.yaml`` therefore pairs
                # ``path: coco8`` with a root already named ``coco8``, and joining the two would
                # look for a ``coco8`` child that does not exist.
                yaml_base = root
                base_notes = (
                    (
                        logging.INFO,
                        f"YOLO data file {data_file} declares path {declared_base!r}, which is not a directory "
                        f"under {root} — resolving splits against the dataset root instead.",
                    ),
                )
    else:
        yaml_base = root

    raw_path: str | None = data.get(split)
    if raw_path is None and split == "val":
        raw_path = data.get("valid")

    if raw_path is None:
        return None, ()  # nothing declared for this split, so the base was never used

    return yaml_base / raw_path, base_notes


def _declared_split_images(root: Path, data_file: Path, split: str) -> tuple[Path | None, _ResolutionNotes]:
    """Resolve the image directory a YAML declares for ``split``, ignoring labels.

    Holds the ``path:`` base and containment rules that apply to any declared split. Format
    detection needs the declared images on their own, so deriving the matching labels
    directory is left to :func:`_parse_yaml_split_dirs`.

    Raises:
        OSError: File I/O failure reading ``data_file``.
        ValueError: Unexpected value type inside the YAML mapping.
        TypeError: Unexpected type inside the YAML mapping.
        yaml.YAMLError: Malformed YAML content.

    Args:
        root: Dataset root directory.
        data_file: Path to ``data.yaml`` or ``data.yml``.
        split: One of ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        ``(images_dir, notes)`` when the YAML declares a directory that exists inside *root*,
        otherwise ``(None, notes)``.
    """
    split_images, base_notes = _declared_split_path(root, data_file, split)
    if split_images is None:
        return None, ()
    # Path traversal guard: reject yaml-declared paths that escape
    # the dataset root (e.g. "../../other_project/val/images").
    if not _within_root(split_images, root):
        # Rejecting a declaration silently used to leave the caller reporting a missing data
        # file, so each refusal names the key and the path it resolved to.
        return None, base_notes + (
            (
                logging.DEBUG,
                f"YOLO split {split!r} declared at {split_images} resolves outside the dataset root "
                f"{root} — ignoring the declaration.",
            ),
        )
    if not split_images.is_dir():
        return None, base_notes + (
            (
                logging.DEBUG,
                f"YOLO split {split!r} declared at {split_images} is not a directory — ignoring the declaration.",
            ),
        )
    return split_images, base_notes


def _parse_yaml_split_dirs(
    root: Path, data_file: Path, split: str
) -> tuple[tuple[Path, Path] | None, _ResolutionNotes]:
    """Parse ``data_file`` and resolve image *and* label dirs for ``split``.

    Resolves without logging: a rejected declaration is reported through the returned
    notes so the caller decides whether it is worth a message.

    Raises:
        OSError: File I/O failure reading ``data_file``.
        ValueError: Unexpected value type inside the YAML mapping.
        TypeError: Unexpected type inside the YAML mapping.
        yaml.YAMLError: Malformed YAML content.

    Args:
        root: Dataset root directory.
        data_file: Path to ``data.yaml`` or ``data.yml``.
        split: One of ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        ``((images_dir, labels_dir), notes)`` on success, or ``(None, notes)`` when the YAML
        declares no usable path for the split, the declared path is missing on disk, a path
        traversal is detected, or no labels directory can be derived.
    """
    split_images, base_notes = _declared_split_images(root, data_file, split)
    if split_images is None:
        return None, base_notes

    parts = split_images.parts
    if "images" in parts:
        # Scan ``images`` segments right to left, as Ultralytics does: an earlier one can
        # belong to a parent of the root, and the rightmost segment with an existing
        # ``labels`` sibling is the correct swap target, not merely the last one in the path.
        for idx in (i for i in range(len(parts) - 1, -1, -1) if parts[i] == "images"):
            split_labels = Path(*parts[:idx], "labels", *parts[idx + 1 :])
            # Path traversal guard mirroring the split_images check above: a crafted parts
            # sequence could otherwise swap a component that lands outside root.
            if not _within_root(split_labels, root):
                continue  # traversal detected or unresolvable; skip this candidate
            if split_labels.is_dir():
                return (split_images, split_labels), base_notes
    sub_images = split_images / "images"
    sub_labels = split_images / "labels"
    if sub_images.is_dir() and sub_labels.is_dir():
        return (sub_images, sub_labels), base_notes
    return None, base_notes + (
        (
            logging.WARNING,
            f"YOLO split {split!r} declared at {split_images} exists but its labels directory "
            f"could not be derived — falling back to the Roboflow directory convention.",
        ),
    )


def _resolve_split_from_yaml(
    root: Path, data_file: Path, split: str
) -> tuple[tuple[Path, Path] | None, _ResolutionNotes]:
    """Try to resolve image and label dirs for ``split`` from ``data_file``.

    Turns every failure mode of :func:`_parse_yaml_split_dirs` into a fallback plus notes,
    so no caller has to handle a YAML problem and none of them logs twice.

    Args:
        root: Dataset root directory.
        data_file: Path to ``data.yaml`` or ``data.yml``.
        split: One of ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        ``((images_dir, labels_dir), notes)`` on success, or ``(None, notes)`` when the YAML
        file is absent, declares no usable path for the split, is unreadable, or is malformed.
    """
    if not data_file.exists():
        return None, ()
    try:
        return _parse_yaml_split_dirs(root, data_file, split)
    except OSError:
        return None, ()
    except (ValueError, TypeError) as exc:
        return None, (
            (
                logging.WARNING,
                f"Could not resolve YAML split path for {split!r} in {data_file}: {exc} — "
                f"falling back to Roboflow directory convention.",
            ),
        )
    except yaml.YAMLError as exc:
        return None, (
            (
                logging.WARNING,
                f"Failed to parse YAML file {data_file}: {exc} — falling back to Roboflow directory convention.",
            ),
        )


def _resolve_yolo_split_dirs(root: Path, data_file: Path, split: str) -> tuple[Path, Path]:
    """Resolve image and label directories for a YOLO dataset split.

    Supports both Roboflow (``valid/``) and Ultralytics (``val/``, paths in
    ``data.yaml``) layouts.  When the YAML file declares ``train``/``val``/
    ``test`` path keys the function uses those; otherwise it falls back to the
    existing Roboflow convention with an additional check for ``val/`` when
    ``valid/`` is absent.

    When ``split`` is ``"val"``, the function first queries the YAML for a
    ``"val"`` key and, if absent, retries with a ``"valid"`` key before falling
    back to the filesystem convention.

    Labels are derived from the resolved images path by scanning its
    ``"images"`` segments right to left and swapping the rightmost one whose
    sibling ``"labels"`` directory exists, mirroring the Ultralytics
    ``img2label_paths`` convention.  This handles both trailing-images
    (``val/images``) and intermediate-images (``images/val2017``) layouts,
    including a dataset root nested under an ancestor also named ``images``.

    Args:
        root: Dataset root directory.
        data_file: Path to ``data.yaml`` or ``data.yml``.
        split: One of ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        ``(images_dir, labels_dir)`` as resolved :class:`~pathlib.Path` objects.
    """
    return _resolve_yolo_split_dirs_with_notes(root, data_file, split)[0]


def _resolve_yolo_split_dirs_with_notes(
    root: Path, data_file: Path, split: str
) -> tuple[tuple[Path, Path], _ResolutionNotes]:
    """Resolve a split as :func:`_resolve_yolo_split_dirs` does, keeping the fallback notes.

    Args:
        root: Dataset root directory.
        data_file: Path to ``data.yaml`` or ``data.yml``.
        split: One of ``"train"``, ``"val"``, or ``"test"``.

    Returns:
        ``((images_dir, labels_dir), notes)``, where *notes* explains any fallback the caller
        may want to report. A caller that only needs the directories uses
        :func:`_resolve_yolo_split_dirs` instead.

    Raises:
        ValueError: If a declared ``test`` split cannot be resolved, unless its path resolves outside the dataset root.
    """
    if split == "test" and data_file.exists():
        try:
            declared_test_path = _load_yaml_mapping(data_file, check_names=False).get("test")
        except (OSError, ValueError, TypeError, yaml.YAMLError):
            declared_test_path = None
        if declared_test_path is not None:
            result, notes = _resolve_split_from_yaml(root, data_file, split)
            if result is not None:
                return result, notes
            try:
                declared_test_images, _ = _declared_split_path(root, data_file, split)
                if declared_test_images is None:
                    raise ValueError("No declared test path")
                resolved_test_images = declared_test_images.resolve()
                resolved_root = root.resolve()
            except (OSError, RuntimeError, ValueError, TypeError, yaml.YAMLError) as exc:
                raise ValueError(f"YOLO test split declared in {data_file} could not be resolved") from exc
            # A declaration outside the root is ignored for every split, so it leaves the test split to the
            # directory convention as well. Roboflow exports declare ``test: ../test/images``.
            if resolved_test_images.is_relative_to(resolved_root):
                raise ValueError(f"YOLO test split declared in {data_file} could not be resolved")

    result, notes = _resolve_split_from_yaml(root, data_file, split)
    if result is not None:
        return result, notes

    roboflow_map = {"train": "train", "val": "valid", "test": "test"}
    mapped = roboflow_map.get(split, split)
    img_dir = root / mapped / "images"
    lb_dir = root / mapped / "labels"

    if split == "val" and not img_dir.exists():
        for alt in _VALID_VAL_DIR_NAMES:
            candidate = root / alt / "images"
            candidate_labels = root / alt / "labels"
            if candidate.is_dir() and candidate_labels.is_dir():
                return (candidate, candidate_labels), notes

    return (img_dir, lb_dir), notes


def _validate_yolo_test_split(images_dir: Path, labels_dir: Path) -> None:
    """Validate the filesystem contract for a YOLO test split.

    A missing image directory means that the split is unavailable and may be
    replaced with validation data.  Once the image directory exists, an empty
    image directory or missing labels directory is invalid test data and must
    propagate as an error instead of being relabeled as validation data.  An
    existing labels directory may contain omitted or empty label files for
    legitimate background images.

    Args:
        images_dir: Resolved directory containing test images.
        labels_dir: Resolved directory containing test labels.

    Raises:
        YoloSplitUnavailableError: If the test image directory is absent.
        ValueError: If the test images or labels directory is unusable.
    """
    if not images_dir.is_dir():
        if images_dir.is_symlink():
            raise ValueError(f"YOLO test images directory is an invalid symlink: {images_dir}")
        raise YoloSplitUnavailableError(f"YOLO test images directory not found: {images_dir}")
    if not labels_dir.is_dir():
        raise ValueError(f"YOLO test labels directory not found: {labels_dir}")

    image_paths = _list_yolo_image_paths(str(images_dir))
    if not image_paths:
        raise ValueError(f"YOLO test images directory contains no supported images: {images_dir}")


class ConvertYolo:
    """Converts supervision Detections to the target dict format expected by RF-DETR.

    Args:
        include_masks: whether to include segmentation masks.
        include_keypoints: whether to include pose keypoints.
        num_keypoints: Number of keypoints per instance when keypoints are enabled.

    Examples:
        >>> import numpy as np
        >>> from supervision import Detections
        >>> from PIL import Image
        >>> # Create a sample image and target
        >>> image = Image.new("RGB", (100, 100))
        >>> detections = Detections(
        ...     xyxy=np.array([[10, 20, 30, 40]]),
        ...     class_id=np.array([0])
        ... )
        >>> target = {"image_id": 0, "detections": detections}
        >>> # Create converter
        >>> converter = ConvertYolo(include_masks=False)
        >>> # Call converter
        >>> img, result = converter(image, target)
        >>> sorted(result.keys())
        ['area', 'boxes', 'image_id', 'iscrowd', 'labels', 'orig_size', 'size']
        >>> result["boxes"].shape
        torch.Size([1, 4])
        >>> result["labels"].tolist()
        [0]
        >>> result["image_id"].tolist()
        [0]
    """

    def __init__(self, include_masks: bool = False, include_keypoints: bool = False, num_keypoints: int = 0):
        self.include_masks = include_masks
        self.include_keypoints = include_keypoints
        self.num_keypoints = num_keypoints

    def __call__(self, image: Image.Image, target: dict[str, Any]) -> tuple[Image.Image, dict[str, torch.Tensor]]:
        """Convert image and YOLO detections to RF-DETR format.

        Args:
            image: PIL Image
            target: dict with 'image_id' and 'detections'

        Returns:
            tuple of (image, target_dict)
        """
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        detections = target["detections"]

        if len(detections) > 0:
            boxes = torch.from_numpy(detections.xyxy).to(torch.float32)
            classes = torch.from_numpy(detections.class_id).to(torch.int64)
        else:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            classes = torch.zeros((0,), dtype=torch.int64)

        # clamp and filter
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]

        target_out: dict[str, torch.Tensor] = {}
        target_out["boxes"] = boxes
        target_out["labels"] = classes
        target_out["image_id"] = image_id

        # compute area after clamp
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        target_out["area"] = area

        iscrowd = torch.zeros((classes.shape[0],), dtype=torch.int64)
        target_out["iscrowd"] = iscrowd

        if self.include_masks:
            if detections.mask is not None and np.size(detections.mask) > 0:
                masks = torch.from_numpy(detections.mask[keep.cpu().numpy()]).to(torch.uint8)
                target_out["masks"] = masks
            else:
                target_out["masks"] = torch.zeros((0, h, w), dtype=torch.uint8)

            target_out["masks"] = target_out["masks"].bool()

        if self.include_keypoints:
            raw_keypoints = target.get("keypoints")
            if raw_keypoints is None:
                # Allocate with pre-filter size so `keep` indexing below is valid
                keypoints = torch.zeros((keep.shape[0], self.num_keypoints, 3), dtype=torch.float32)
            else:
                keypoints = torch.as_tensor(raw_keypoints, dtype=torch.float32).reshape(-1, self.num_keypoints, 3)
            target_out["keypoints"] = keypoints[keep]

        target_out["orig_size"] = torch.as_tensor([int(h), int(w)])
        target_out["size"] = torch.as_tensor([int(h), int(w)])

        return image, target_out


class YoloDetection(VisionDataset):  # type: ignore[misc]  # torchvision ships no py.typed, so the base is Any
    """YOLO format dataset with lazy image loading and optional mask support.

    Both detection (``include_masks=False``) and segmentation (``include_masks=True``) paths use a lazy backend: image
    pixels are loaded on demand inside ``__getitem__`` rather than at construction time, which keeps peak RAM
    proportional to the number of annotations rather than to ``N × H × W``.

    Images without a matching ``.txt`` label file are treated as *background* images and produce empty detections.  This
    ensures that datasets containing a mix of annotated and unannotated images are handled correctly in both single-GPU
    and multi-GPU training. If multiple readable images share a nonempty label file, the loader keeps each image's
    annotations and logs one warning per shared file in the split. Without a file identity it compares filenames
    instead, so aliases with different names may go undetected.

    This class provides a VisionDataset interface compatible with RF-DETR training, matching the API of CocoDetection.

    Args:
        img_folder: Path to the directory containing images
        lb_folder: Path to the directory containing YOLO annotation .txt files
        data_file: Path to data.yaml file containing class names and dataset info
        transforms: Optional transforms to apply to images and targets
        include_masks: Whether to load segmentation masks (for YOLO segmentation format).
            When True polygons are parsed and rasterized on demand; when False only bounding-box coordinates are stored.
        include_keypoints: Whether to load Ultralytics YOLO pose keypoints.
        num_keypoints_per_class: Optional keypoint schema used by RF-DETR.
        num_channels: Input channel count of the model the dataset feeds (``ModelConfig.num_channels``).  ``3`` (the
            default) loads RGB, ``1`` grayscale and ``4`` RGBA, for which every image must store a fourth channel.
        skip_unreadable: If ``True``, a failed image read is retried (while the dataset is built, only until the pauses
            of all header retries reach a fixed total budget, after which each remaining header is read once), and an
            image that stays unreadable is replaced
            by the next readable sample, image and labels together, with an error naming the file logged (see
            :func:`~rfdetr.datasets.io_utils.read_image_or_substitute`).  The same applies while the dataset is built:
            an image whose header stays unreadable is kept at its index, to be substituted when requested, instead of
            raising from the constructor.  That sample stays substituted for the rest of the run, even if its file is
            repaired, because its labels were not kept; one warning at the end of the build counts such samples.  The
            constructor still raises ``RuntimeError`` when more than 10 headers in a row are unreadable, counting on
            from the last image to the first, or every header of a dataset with fewer images, since the dataset or its
            filesystem is then broken.  Meant for training splits only: a substituted sample is a duplicate, which
            would distort evaluation.  ``False`` (the default) raises on the first failed read, with an error type that
            depends on when the image fails.  A header that cannot be read while the dataset is built raises Pillow's
            own error from the constructor, not wrapped: an ``OSError`` such as ``FileNotFoundError`` or
            ``PIL.UnidentifiedImageError`` for a missing or unidentifiable file, or a ``ValueError`` or
            ``SyntaxError`` for some corrupt headers, such as a PNG ``pHYs`` chunk shorter than its 9 bytes.  An image
            whose header reads but whose pixels do not raises ``ValueError("Could not read image from path: ...")``,
            chained to the decoder's error, when its sample is requested.
        draft_size: Positive minimum decoded JPEG size on both axes, or ``None`` (the default) for full size. A
            larger JPEG is decoded at a reduced size and its boxes and keypoints are scaled to match, as in
            :class:`~rfdetr.datasets.coco.CocoDetection`. See :func:`~rfdetr.datasets.coco.draft_size_for_transforms`
            for when it applies: training splits only, and never with ``include_masks``.
    """

    def __init__(
        self,
        img_folder: str,
        lb_folder: str,
        data_file: str,
        transforms: Compose | None = None,
        include_masks: bool = False,
        include_keypoints: bool = False,
        num_keypoints_per_class: list[int] | None = None,
        num_channels: int = 3,
        skip_unreadable: bool = False,
        draft_size: int | None = None,
    ):
        if include_masks and include_keypoints:
            raise ValueError("YOLO segmentation masks and keypoints cannot be loaded at the same time.")
        if include_masks and draft_size is not None:
            raise ValueError("draft_size is not supported with YOLO segmentation masks.")
        if draft_size is not None and draft_size <= 0:
            raise ValueError("draft_size must be positive.")
        image_mode(num_channels)  # refuse a channel count image files cannot supply before reading labels
        super().__init__(img_folder)
        self._transforms = transforms
        self._skip_unreadable = skip_unreadable
        self.include_masks = include_masks
        self.include_keypoints = include_keypoints
        self.keypoint_schema: YoloKeypointSchema | None
        if include_keypoints:
            try:
                self.keypoint_schema = infer_yolo_keypoint_schema(data_file)
            except (FileNotFoundError, ValueError, OSError) as exc:
                raise ValueError(f"Invalid YOLO pose data file {data_file!r}: {exc}") from exc
        else:
            self.keypoint_schema = None
        self.num_keypoints = max(num_keypoints_per_class or [], default=0)
        if self.keypoint_schema is not None:
            self.num_keypoints = max(self.keypoint_schema.num_keypoints_per_class, default=self.num_keypoints)
        self.prepare = ConvertYolo(
            include_masks=include_masks,
            include_keypoints=include_keypoints,
            num_keypoints=self.num_keypoints,
        )
        # Equivalent to `include_keypoints` (the schema is set exactly on that path, and a failed
        # inference re-raises), stated this way so the non-None schema below is provable.
        if self.keypoint_schema is not None:
            self.sv_dataset = _build_lazy_yolo_keypoint_dataset(
                img_folder,
                lb_folder,
                data_file,
                self.keypoint_schema,
                skip_unreadable,
            )
        elif include_masks:
            self.sv_dataset = _build_lazy_yolo_segmentation_dataset(img_folder, lb_folder, data_file, skip_unreadable)
        else:
            self.sv_dataset = _build_lazy_yolo_detection_dataset(img_folder, lb_folder, data_file, skip_unreadable)

        self.sv_dataset.num_channels = num_channels
        self.sv_dataset.draft_size = draft_size
        self.classes = self.sv_dataset.classes
        self.ids = list(range(len(self.sv_dataset)))

        # Create COCO-compatible API for evaluation
        self.coco = _build_coco_api_from_samples(self.classes, self.sv_dataset, self.keypoint_schema)

    def __len__(self) -> int:
        return len(self.sv_dataset)

    def __getitem__(self, idx: int) -> tuple[Image.Image | torch.Tensor, dict[str, Any] | None]:
        if self._skip_unreadable:
            # Only the image read is retried and substituted; label and transform errors below still raise.
            idx, rgb_image = read_image_or_substitute(
                self.sv_dataset.read_image,
                idx,
                len(self.sv_dataset),
                lambda index: self.sv_dataset.get_image_info(index).image_path,
            )
            detections = self.sv_dataset.sample_for(idx, rgb_image).to_detections()
        else:
            image_path, rgb_image, detections = self.sv_dataset[idx]
        image_id = self.ids[idx]

        img = Image.fromarray(rgb_image)

        target: dict[str, Any] = {"image_id": image_id, "detections": detections}
        if self.include_keypoints:
            target["keypoints"] = self.sv_dataset.sample_for(idx, rgb_image).keypoints
        prepared_image, prepared_target = self.prepare(img, target)

        if self._transforms is not None:
            return self._transforms(prepared_image, prepared_target)

        return prepared_image, prepared_target


def build_roboflow_from_yolo(image_set: str, args: Any, resolution: int | tuple[int, int]) -> YoloDetection:
    """Build a YOLO-format dataset from Roboflow or Ultralytics directory layouts.

    Supports both Roboflow (``train/valid/test``) and Ultralytics (``train/val/test``,
    with ``data.yaml`` path keys) directory structures.  Split directories are resolved
    via :func:`_resolve_yolo_split_dirs`.

    Args:
        image_set: Dataset split to load. One of ``"train"``, ``"val"``, or
            ``"test"``.
        args: Argument namespace. The following attributes are consumed:
            ``dataset_dir``, ``square_resize_div_64``, ``segmentation_head``,
            ``multi_scale``, ``expanded_scales``,
            ``patch_size``, and ``num_windows`` are required. ``aug_config``,
            ``scale_jitter``, keypoint fields, and ``augmentation_backend`` are
            optional and retain documented safe defaults.
        resolution: Target resolution in pixels: a side length, or ``(height, width)``.

    Returns:
        A :class:`YoloDetection` dataset instance ready for use with a DataLoader.

    Raises:
        AttributeError: If a required dataset or transform option is absent.
        FileNotFoundError: If the configured dataset root does not exist.
        ValueError: If keypoint training lacks a valid keypoint schema.
    """
    root = Path(args.dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"YOLO dataset root not found: {root}")

    # Prefer data.yaml; fall back to data.yml if present; default to data.yaml for error reporting
    data_file = find_yolo_data_file(root, default=root / "data.yaml")
    assert data_file is not None
    split_key = image_set.split("_")[0]
    (img_folder, lb_folder), resolution_notes = _resolve_yolo_split_dirs_with_notes(root, data_file, split_key)
    # The builder is the only caller that acts on the resolved directories, so it reports the
    # fallbacks; the detection and validity gates resolve the same split without repeating them.
    for note_level, note_message in resolution_notes:
        logger.log(note_level, note_message)
    for split_dir in (img_folder, lb_folder):
        # Containment applies wherever the directory came from, including the Roboflow
        # convention: reaching outside the root through a symlinked split is refused here
        # rather than silently read, matching what the gates already report.
        if split_dir.is_dir() and not _within_root(split_dir, root):
            raise ValueError(f"YOLO split directory resolves outside the dataset root {root}: {split_dir}")
    if split_key == "test":
        _validate_yolo_test_split(img_folder, lb_folder)
    # Model-dependent pipeline options are mandatory for direct builder calls.
    square_resize_div_64 = args.square_resize_div_64
    include_masks = args.segmentation_head
    multi_scale = MultiScale.from_value(args.multi_scale)
    expanded_scales = args.expanded_scales
    patch_size = args.patch_size
    num_windows = args.num_windows
    aug_config = getattr(args, "aug_config", None)
    scale_jitter = getattr(args, "scale_jitter", True)
    include_keypoints = getattr(args, "use_grouppose_keypoints", False)
    num_keypoints_per_class = getattr(args, "num_keypoints_per_class", [])
    keypoint_flip_pairs = resolve_keypoint_flip_pairs(args, include_keypoints=include_keypoints)
    resolved_augmentation_backend = resolve_backend_for_build(getattr(args, "augmentation_backend", "cpu"))
    gpu_postprocess = is_gpu_postprocess(resolved_augmentation_backend)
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

    if include_keypoints:
        try:
            infer_yolo_keypoint_schema(data_file)
        except (FileNotFoundError, ValueError, OSError) as exc:
            raise ValueError(f"Invalid YOLO pose data file {data_file!r}: {exc}") from exc

    if square_resize_div_64:
        dataset = YoloDetection(
            img_folder=str(img_folder),
            lb_folder=str(lb_folder),
            data_file=str(data_file),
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
            num_channels=getattr(args, "num_channels", 3),
            skip_unreadable=skip_unreadable,
            draft_size=draft_size,
        )
    else:
        dataset = YoloDetection(
            img_folder=str(img_folder),
            lb_folder=str(lb_folder),
            data_file=str(data_file),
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
            num_channels=getattr(args, "num_channels", 3),
            skip_unreadable=skip_unreadable,
            draft_size=draft_size,
        )
    return dataset
