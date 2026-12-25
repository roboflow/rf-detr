# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Calibration data for the static-quantization export paths.

ONNX, OpenVINO and TensorRT derive activation ranges from representative inputs. They share the default prediction
resize and normalization conventions here without importing each other's runtime dependencies.

The accepted forms mirror ``RFDETR.export``'s *calibration_data* keyword: a directory of images, a ``.npy`` file, or an
array. A directory is the normal case and the only one where preprocessing happens here; arrays are taken as already
prepared.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rfdetr.export._runtime.preprocess import IMAGENET_MEAN, IMAGENET_STD, preprocess_to_nchw
from rfdetr.utilities.logger import get_logger

logger = get_logger()

#: Image suffixes read from a *calibration_data* directory.
IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

#: Fewest calibration samples the INT8 paths (ONNX, OpenVINO and TensorRT) accept without a warning. A conservative
#: heuristic floor, not a measured threshold: min/max activation ranges taken from a handful of images rarely cover
#: what the model sees in deployment, and the resulting model still loads and runs, so the accuracy loss is otherwise
#: silent.
MIN_CALIBRATION_SAMPLES: int = 32

#: Lowest and highest value a pixel takes once normalized as :func:`preprocess_to_nchw` does: a 0 and a 1 intensity,
#: on whichever channel's ImageNet statistics stretch them furthest.
_NORMALIZED_RANGE: tuple[float, float] = (
    min(-mean / std for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)),
    max((1 - mean) / std for mean, std in zip(IMAGENET_MEAN, IMAGENET_STD, strict=True)),
)

#: How far past :data:`_NORMALIZED_RANGE` a sample may reach before it is reported: one whole 0-1 intensity range on
#: the channel with the smallest ImageNet std. Resampling overshoot or a slightly different normalization stays inside
#: it; raw 0-255 pixels stored as floats do not.
_NORMALIZED_SLACK: float = 1 / min(IMAGENET_STD)


def warn_if_too_few_samples(count: int) -> None:
    """Log a warning when calibration is about to run on fewer than :data:`MIN_CALIBRATION_SAMPLES` samples.

    Args:
        count: Number of calibration samples the quantizer will use.

    Examples:
        >>> warn_if_too_few_samples(MIN_CALIBRATION_SAMPLES)  # at the floor: silent
    """
    if count < MIN_CALIBRATION_SAMPLES:
        logger.warning(
            f"Calibrating INT8 quantization on only {count} sample(s). Fewer than {MIN_CALIBRATION_SAMPLES} "
            "representative images often yields activation ranges that cost accuracy; pass more calibration data."
        )


def has_image_name(path: Path) -> bool:
    """Tell whether a file named like *path* is read as a calibration image, whether or not it exists.

    Args:
        path: The file's path; only its name is looked at.

    Returns:
        ``True`` for a name with an image suffix that is not a macOS AppleDouble sidecar (``._name.jpg``).

    Examples:
        >>> from pathlib import Path
        >>> [has_image_name(Path(name)) for name in ("a.JPG", "._a.jpg", "a.npy")]
        [True, False, False]
    """
    return path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith("._")


def is_image_file(path: Path) -> bool:
    """Tell whether *path* is a file a *calibration_data* directory contributes as an image.

    Only regular files with an image suffix count: a subdirectory named like an image does not, and neither does a
    macOS AppleDouble sidecar (``._name.jpg``), which carries an image suffix but holds resource-fork metadata, not
    pixels. Only the name and the file type are looked at; the file is not opened.

    Args:
        path: A directory entry.

    Returns:
        ``True`` if *path* is read as a calibration image.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = (Path(tmp) / "a.jpg").write_bytes(b"")
        ...     _ = (Path(tmp) / "._a.jpg").write_bytes(b"")
        ...     (Path(tmp) / "sub.jpg").mkdir()
        ...     sorted(p.name for p in Path(tmp).iterdir() if is_image_file(p))
        ['a.jpg']
    """
    return has_image_name(path) and path.is_file()


def _image_paths(directory: Path, max_images: int) -> list[Path]:
    """Return up to *max_images* image files from *directory*, sorted by name.

    Only the entries :func:`is_image_file` accepts count.

    Args:
        directory: Directory to read images from.
        max_images: Maximum number of files to return.

    Returns:
        Sorted image paths, at most *max_images* of them.

    Raises:
        ValueError: If *directory* holds no readable image.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = (Path(tmp) / "b.jpg").write_bytes(b"")
        ...     _ = (Path(tmp) / "a.png").write_bytes(b"")
        ...     [p.name for p in _image_paths(Path(tmp), max_images=5)]
        ['a.png', 'b.jpg']
    """
    paths = sorted(p for p in directory.iterdir() if is_image_file(p))
    if not paths:
        raise ValueError(f"No calibration images found in {directory}. Supported suffixes: {sorted(IMAGE_SUFFIXES)}.")
    return paths[:max_images]


def _arrays_from_samples(
    array: NDArray[Any], height: int, width: int, channels: int = 3, *, verbose: bool = True
) -> Iterator[NDArray[np.float32]]:
    """Yield one ``(1, C, H, W)`` float32 batch per sample of a pre-normalized calibration array.

    Each sample is also compared with the values ImageNet normalization can produce (:data:`_NORMALIZED_RANGE`, plus
    :data:`_NORMALIZED_SLACK` on each side). One that falls outside -- raw 0-255 pixels stored as floats, say -- is
    logged with a warning, once per sample when *verbose*, and still used: its activation ranges will not match what the
    model sees at inference. Pixels scaled to 0-1 but never normalized fall inside that range, so they cannot be told
    apart from normalized data and calibrate wrong without a warning.

    Args:
        array: Samples shaped ``(N, C, H, W)``, already normalized the way the model expects.
        height: Spatial height the graph was exported at.
        width: Spatial width the graph was exported at.
        channels: Channel count the graph expects.
        verbose: Log the out-of-range warnings; ``False`` for a later pass over samples an earlier pass has already
            reported. The checks that raise are kept.

    Yields:
        One single-sample batch per row of *array*.

    Raises:
        ValueError: If *array* is not rank 4, is not floating point (raw ``uint8`` pixels are not normalized), or its
            channel count or spatial dimensions do not match the graph.

    Examples:
        >>> import numpy as np
        >>> batches = list(_arrays_from_samples(np.zeros((2, 3, 4, 4), dtype=np.float32), height=4, width=4))
        >>> len(batches), batches[0].shape
        (2, (1, 3, 4, 4))
    """
    if array.ndim != 4:
        raise ValueError(f"Calibration array must be rank 4 (N, C, H, W); got shape {array.shape}.")
    expected = f"(N, {channels}, {height}, {width})"
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(
            f"Calibration array must be floating point and already normalized, shaped {expected}; got dtype "
            f"{array.dtype}. Pass a directory of images instead to have them preprocessed for you."
        )
    if array.shape[1] != channels:
        raise ValueError(
            f"Calibration array has {array.shape[1]} channel(s) but the graph expects {channels}: expected shape "
            f"{expected}, got {array.shape}."
        )
    if array.shape[2] != height or array.shape[3] != width:
        raise ValueError(
            f"Calibration array is {array.shape[2]}x{array.shape[3]} but the graph expects {height}x{width}. "
            "Pass a directory of images instead to have them resized for you."
        )
    low, high = _NORMALIZED_RANGE[0] - _NORMALIZED_SLACK, _NORMALIZED_RANGE[1] + _NORMALIZED_SLACK
    for index, sample in enumerate(array):
        batch = np.ascontiguousarray(sample[None], dtype=np.float32)
        # Measured on the converted batch, so a memory-mapped sample is paged in once. A NaN compares false either way
        # and is left to the quantizer, which refuses it.
        smallest, largest = float(batch.min()), float(batch.max())
        if verbose and (smallest < low or largest > high):
            logger.warning(
                f"Calibration sample {index} spans {smallest:.4g} to {largest:.4g}, outside the {low:.4g} to "
                f"{high:.4g} an image normalized as predict() does stays within. Its activation ranges will not match "
                "inference: normalize the array with the ImageNet mean and std, or pass a directory of images instead."
            )
        yield batch


def calibration_batches(
    calibration_data: str | Path | NDArray[Any],
    *,
    height: int,
    width: int,
    channels: int = 3,
    max_images: int = 100,
    verbose: bool = True,
) -> Generator[NDArray[np.float32], None, None]:
    """Yield ``(1, C, H, W)`` float32 batches to calibrate activation ranges with.

    Directory images are turned upright for EXIF orientation and resized and normalized using the defaults of
    :meth:`~rfdetr.detr.RFDETR.predict`. Files support grayscale, RGB and RGBA models. For RGBA, each image must
    store alpha. Use a preprocessed array for other channel counts.
    A ``.npy`` path or array is taken as already preprocessed and is passed through unchanged. A ``.npy`` file is
    memory-mapped rather than read up front, so only the samples being converted are paged in.

    The ONNX and OpenVINO quantizers materialize the whole sequence before calibrating (ONNX Runtime rewinds its
    reader, NNCF takes a sized dataset), so their peak memory grows with the number of samples: roughly
    ``N * C * H * W * 4`` bytes. The TensorRT quantizer consumes them lazily, one export batch at a time, so its memory
    grows with ``batch_size`` rather than with the number of samples.

    Args:
        calibration_data: Directory of images, path to a ``.npy`` file, or a preprocessed array.
        height: Spatial height the graph was exported at.
        width: Spatial width the graph was exported at.
        channels: Channel count the graph expects.
        max_images: Maximum images read from a directory. An array or ``.npy`` file is used whole and is not capped
            by this value -- slice it before passing it in to calibrate on fewer samples.
        verbose: Log a warning for each array or ``.npy`` sample outside the range normalized images stay within;
            ``False`` for a quantizer's later pass over data its first pass has already reported. Every check that
            raises still runs. Images read from a directory are normalized here and are never warned about.

    Yields:
        One preprocessed single-image batch at a time.

    Raises:
        ValueError: If *calibration_data* names a path that does not exist or holds no usable image, if a ``.npy`` file
            holds pickled objects rather than a numeric array, or if a directory entry with an image suffix cannot be
            identified by Pillow or cannot supply the requested channels. Image errors name the file and are raised
            when its batch is drawn. Arrays and ``.npy`` files are checked for rank, dtype, channel count and spatial
            size when the first batch is drawn.

    Examples:
        >>> import numpy as np
        >>> len(list(calibration_batches(np.zeros((3, 3, 8, 8), dtype=np.float32), height=8, width=8)))
        3
    """
    if isinstance(calibration_data, np.ndarray):
        yield from _arrays_from_samples(calibration_data, height, width, channels, verbose=verbose)
        return

    path = Path(calibration_data)
    if not path.exists():
        raise ValueError(f"Calibration data path does not exist: {path}")
    if path.is_file():
        if path.suffix.lower() != ".npy":
            raise ValueError(f"Calibration file must be a .npy array; got {path.name}.")
        try:
            # allow_pickle=False: a calibration file is data, never code -- refuse object arrays outright.
            array = np.load(path, mmap_mode="r", allow_pickle=False)
        except ValueError as exc:
            raise ValueError(f"Calibration file {path} is not a plain numeric .npy array: {exc}") from exc
        yield from _arrays_from_samples(array, height, width, channels, verbose=verbose)
        return

    from PIL import Image, UnidentifiedImageError  # Pillow is an inference-time dependency, not an import-time one.

    from rfdetr.utilities.exif import exif_orientation, upright_image  # imports Pillow, so it waits until here too

    for image_path in _image_paths(path, max_images):
        try:
            image = Image.open(image_path)
        except UnidentifiedImageError as exc:
            raise ValueError(
                f"Calibration image {image_path} is not a readable image. Remove it from the directory or replace it."
            ) from exc
        with image:
            # Read before the pixels load; the photo is then calibrated upright, as training and predict() see it.
            orientation = exif_orientation(image)
            image.load()
            upright = upright_image(image, orientation)
            try:
                batch = preprocess_to_nchw(upright, height=height, width=width, channels=channels)
            except ValueError as exc:
                raise ValueError(f"Calibration image {image_path}: {exc}") from exc
        yield batch
