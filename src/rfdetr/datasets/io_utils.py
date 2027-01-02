# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Image decoding shared by the dataset readers, independent of any annotation format.

The module exposes two output-type families sharing one decoder policy: :func:`decode_image` and
:func:`decode_image_bytes` return NumPy arrays, while :func:`decode_pil_image` and :func:`decode_pil_image_bytes` return
PIL images; see below for why the split exists.  Most of the array-out speedup :func:`decode_image` describes comes from
skipping Pillow's ``convert("RGB")`` and ``np.array`` copies rather than from a faster codec: the raw libjpeg-turbo
decode itself is only about 12% faster, since Pillow's wheels link the same library.  Readers whose transforms take a
PIL image, ``CocoDetection`` and the WebDataset reader, use :func:`decode_pil_image` and :func:`decode_pil_image_bytes`
instead: same policy, but a Pillow-decoded image is returned as is, because copying it into an array only for the caller
to copy it back with ``Image.fromarray`` slowed their data loading on large PNG and BMP files (#1544). ``YoloDetection``
still wraps the arrays of ``_LazyYoloDetectionDataset`` with ``Image.fromarray``, as it did before ``simplejpeg``
support; that keeps its non-JPEG files (and any JPEG ``simplejpeg`` rejects) paying the same copy into an array and back
that :func:`decode_pil_image` avoids for its own callers, a scope call deferred rather than folded into this fix.
"""

from __future__ import annotations

import builtins
import errno
import io
import json
import struct
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import IO, Any, TypeVar

import numpy as np
from numpy.typing import NDArray

try:
    import simplejpeg  # type: ignore[import-untyped,import-not-found,unused-ignore]
except ImportError:  # optional (``rfdetr[train]``); JPEG decoding falls back to Pillow without it
    simplejpeg = None
from PIL import Image, JpegImagePlugin, TiffImagePlugin, UnidentifiedImageError

from rfdetr.datasets._pillow_worker import convert_image, image_mode, open_image
from rfdetr.utilities.exif import exif_orientation, swaps_axes, tiff_orientation, upright_image
from rfdetr.utilities.logger import get_logger

logger = get_logger()

_T = TypeVar("_T")

_JPEG_SOI = b"\xff\xd8"

# Reads of one image before it is judged unreadable: a short read off network storage raises the same ``OSError``
# Pillow raises for a file that is truncated on disk, and only a second read tells the two apart.
_IMAGE_READ_ATTEMPTS = 3
_IMAGE_READ_BACKOFF_SECONDS = 0.5
# Following samples tried in place of an unreadable one; bounded so that a broken dataset or filesystem still raises.
_MAX_SUBSTITUTIONS = 10
# ``errno`` values of an ``OSError`` raised because this process ran out of file descriptors (``EMFILE``, ``ENFILE``),
# memory (``ENOMEM``) or processes to start the decoder in (``EAGAIN``): the read may succeed later, but the file it
# reads is no less healthy, so it is retried and never substituted.
_PROCESS_RESOURCE_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE, errno.ENOMEM, errno.EAGAIN})

#: Formats sent straight to the worker under a raised limit. Their plugins can check the process limit on open,
#: sometimes against a different size such as a GIF disposal area. JPEG and TIFF are checked by header size instead.
_FORMATS_CHECKING_LIMIT_ON_OPEN = ("GIF", "GBR", "ICO", "PCX", "FPX")

#: Pixels a COCO box may run past the decoded image before it counts as drawn in another frame.  Annotation tools round
#: box corners, and ``ConvertCoco`` clamps such small overruns without comment.
_BOX_OVERRUN_TOLERANCE = 1.0


def _jpeg_draft_reduction(width: int, height: int, draft_size: int | None) -> int:
    """Return the power-of-two factor ``PIL.Image.draft`` would reduce a JPEG by for a square ``draft_size`` box.

    Mirrors ``JpegImageFile.draft``: the largest of 8, 4, 2 that keeps both axes at or above ``draft_size``, else 1.
    Pinning this factor explicitly matters because libjpeg-turbo can also scale by 3/8, 5/8, ... and would otherwise
    pick a finer, slower reduction than Pillow for the same box.

    Examples:
        >>> _jpeg_draft_reduction(2000, 2000, 700)
        2
        >>> _jpeg_draft_reduction(2000, 2000, None)
        1
        >>> _jpeg_draft_reduction(513, 1024, 512)
        1
    """
    if draft_size is None:
        return 1
    scale = min(width // draft_size, height // draft_size)
    return next((factor for factor in (8, 4, 2) if scale >= factor), 1)


def _pixel_limit(max_image_pixels: int | None) -> int | None:
    """Return the decompression-bomb limit for one decode: Pillow's, raised to ``max_image_pixels`` when that is higher.

    Args:
        max_image_pixels: Per-decode limit, or ``None`` to use ``PIL.Image.MAX_IMAGE_PIXELS`` as is.

    Returns:
        The limit to enforce, or ``None`` when ``PIL.Image.MAX_IMAGE_PIXELS`` is ``None`` (guard disabled).

    Examples:
        >>> _pixel_limit(None) == _pixel_limit(1) == Image.MAX_IMAGE_PIXELS
        True
    """
    limit: int | None = Image.MAX_IMAGE_PIXELS
    if limit is None or max_image_pixels is None:
        return limit
    return max(limit, max_image_pixels)


def _check_decompression_bomb(width: int, height: int, max_image_pixels: int | None = None) -> None:
    """Apply Pillow's decompression-bomb guard to a header size before any pixel buffer is allocated.

    Mirrors ``PIL.Image._decompression_bomb_check`` through public names only.  ``PIL.Image.MAX_IMAGE_PIXELS`` is
    read at call time, so a process-wide override still applies and ``None``
    disables the guard; more than twice the limit raises and more than the limit warns, with Pillow's own wording so
    callers filtering on the message see the same text from either decoder.

    Args:
        width: Full-size image width from the header.
        height: Full-size image height from the header.
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.

    Raises:
        PIL.Image.DecompressionBombError: If ``width * height`` exceeds twice the effective pixel limit.

    Examples:
        >>> _check_decompression_bomb(10, 10)
    """
    limit = _pixel_limit(max_image_pixels)
    if limit is None:
        return

    pixels = max(1, width) * max(1, height)

    if pixels > 2 * limit:
        msg = (
            f"Image size ({pixels} pixels) exceeds limit of {2 * limit} pixels, could be decompression bomb DOS attack."
        )
        raise Image.DecompressionBombError(msg)

    if pixels > limit:
        warnings.warn(
            f"Image size ({pixels} pixels) exceeds limit of {limit} pixels, could be decompression bomb DOS attack.",
            Image.DecompressionBombWarning,
        )


def _open_image(source: Path | IO[bytes], max_image_pixels: int | None) -> Image.Image:
    """Open an image with Pillow, checking its size against ``max_image_pixels`` instead of Pillow's limit alone.

    ``Image.open`` checks the size only against ``PIL.Image.MAX_IMAGE_PIXELS``, and changing that global, even
    briefly, would raise the limit for every other thread. With a raised limit, :func:`_decode_with_pillow` first
    routes images that could trigger a plugin's own check to the worker. Calling plugins directly here skips the
    additional check in ``Image.open`` so :func:`_check_decompression_bomb` can apply the per-decode limit. A header
    the format plugin rejects with ``ValueError`` is reported as unidentifiable, as
    :func:`~rfdetr.datasets._pillow_worker.open_image` reports it.

    Args:
        source: Image file path, or a binary stream positioned at the start of the encoded bytes.
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.

    Returns:
        The opened image, with its pixels not yet decoded.

    Raises:
        PIL.UnidentifiedImageError: If no Pillow plugin recognises the image, or the one that does rejects its header.
        PIL.Image.DecompressionBombError: If the image has more than twice the limit in force.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="PNG")
        >>> _open_image(io.BytesIO(encoded.getvalue()), max_image_pixels=10).size
        (4, 2)
    """
    if _process_limit_below(max_image_pixels) is None:
        return open_image(source)
    stream: IO[bytes]
    if isinstance(source, Path):
        stream = source.open("rb")
        owns_stream = True
    else:
        stream = source
        owns_stream = False
    try:
        prefix = stream.read(16)
        Image.init()
        for image_format in Image.ID:
            factory, accept = Image.OPEN[image_format]
            try:
                accepted = accept is None or accept(prefix)
                if not accepted or isinstance(accepted, str):
                    continue
                stream.seek(0)
                image = factory(stream, "")
            except (SyntaxError, IndexError, TypeError, struct.error):
                continue  # the errors ``Image.open`` treats as "not this format"
            except ValueError as exc:  # ``Image.open`` stops at this one too
                raise UnidentifiedImageError(f"cannot identify image file {source!r}: {exc}") from exc
            _check_decompression_bomb(*image.size, max_image_pixels)
            image._exclusive_fp = owns_stream
            return image
    except BaseException:
        if owns_stream:
            stream.close()
        raise
    if owns_stream:
        stream.close()
    raise UnidentifiedImageError(f"cannot identify image file {source!r}")


def _upright_decode(
    image: Image.Image, scales: tuple[float, float], orientation: int
) -> tuple[Image.Image, tuple[float, float]]:
    """Turn a decoded image upright for its EXIF orientation, keeping each decode scale with the axis it measures.

    Args:
        image: Decoded RGB image in the order the file stores its pixels.
        scales: Horizontal and vertical decode scales of ``image``, measured on the stored axes.
        orientation: The file's EXIF orientation.

    Returns:
        The upright image and its horizontal/vertical decode scales; a quarter turn swaps the two.

    Examples:
        >>> image, scales = _upright_decode(Image.new("RGB", (6, 2)), (0.5, 0.25), orientation=6)
        >>> image.size, scales
        ((2, 6), (0.25, 0.5))
    """
    if swaps_axes(orientation):
        scales = (scales[1], scales[0])
    return upright_image(image, orientation), scales


def _jpeg_orientation(data: bytes) -> int:
    """Read the EXIF orientation of encoded JPEG bytes from their header, without decoding any pixels.

    Args:
        data: Encoded JPEG bytes.

    Returns:
        The orientation, or ``1`` when the header is one Pillow cannot parse.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="JPEG")
        >>> _jpeg_orientation(encoded.getvalue())
        1
    """
    try:
        # The JPEG plugin can check the process limit itself, so the caller screens the header size first.
        with JpegImagePlugin.JpegImageFile(io.BytesIO(data)) as header:
            return exif_orientation(header)
    except (SyntaxError, IndexError, TypeError, struct.error, OSError):
        return 1  # simplejpeg then decodes the bytes, or rejects them for Pillow to report


def _decode_with_pillow(
    source: Path | IO[bytes], draft_size: int | None, max_image_pixels: int | None = None, num_channels: int = 3
) -> tuple[Image.Image, tuple[float, float]]:
    """Decode a file or an in-memory stream through Pillow into an upright image (RGB by default) and its decode scales.

    The Pillow half of the decoder policy every entry point shares: ``PIL.Image.draft`` applies the JPEG reduction when
    ``draft_size`` is set (a no-op for other formats), ``convert("RGB")`` loads the pixels into an image that outlives
    the closed source, and the image is turned upright for its EXIF orientation, as viewers and annotation tools show
    it.

    Pillow reports some corrupt files with a ``SyntaxError`` or a ``ValueError``: a ``ValueError`` while opening, for
    example for a PNG ``pHYs`` chunk shorter than its 9 bytes, and either one while loading the pixels, for example for
    a PNG whose chunk header between two image data chunks is cut short or damaged.  That error is raised here as an
    ``OSError`` chained to it, the type Pillow uses for every other corrupt or truncated file, so callers catch one
    type, in this process and in the decoder process alike.  The ``ValueError`` for a channel count the file cannot
    supply is raised before any pixel is decoded and stays a ``ValueError``.

    With a raised limit, :func:`_checks_process_limit_on_open` identifies images that need the worker before a
    plugin can check the process limit. For other images, the opened header determines whether the pixels can
    be loaded here or need :func:`_decode_in_worker_process`.

    Args:
        source: Image file path, or a binary stream positioned at the start of the encoded bytes.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.
        num_channels: Input channel count of the model: ``1`` decodes to ``L``, ``3`` to ``RGB`` and ``4`` to ``RGBA``.

    Returns:
        Decoded image and its horizontal/vertical decode scales, both ``1.0`` when the decoder did not reduce.

    Raises:
        ValueError: If image files cannot supply *num_channels* channels, or ``num_channels=4`` and the image stores
            no fourth channel.
        OSError: If the file is missing, truncated, unidentifiable or corrupt.
        PIL.Image.DecompressionBombError: If the image has more than twice the effective pixel limit.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.fromarray(np.zeros((32, 64, 3), dtype=np.uint8)).save(encoded, format="JPEG")
        >>> image, scales = _decode_with_pillow(io.BytesIO(encoded.getvalue()), draft_size=16)
        >>> image.mode, image.size, scales
        ('RGB', (32, 16), (0.5, 0.5))
    """
    mode = image_mode(num_channels)
    process_limit = _process_limit_below(max_image_pixels)
    if process_limit is not None and _checks_process_limit_on_open(source, process_limit):
        # Opening this format here would apply Pillow's own limit to it, not ``max_image_pixels``.
        return _decode_in_worker_process(source, draft_size, max_image_pixels, mode, warned=False)
    with _open_image(source, max_image_pixels) as image:
        full_width, full_height = image.size
        if process_limit is None or full_width * full_height <= process_limit:
            if draft_size is not None:
                image.draft("RGB", (draft_size, draft_size))
            orientation = exif_orientation(image)
            rgb_image = convert_image(image, mode, str(source) if isinstance(source, Path) else "The image")
            if image.format == "TIFF":
                # Pillow never reduces a TIFF. Its upright size may become available on open or only after loading.
                full_width, full_height = rgb_image.size
            return _upright_decode(
                rgb_image, (rgb_image.width / full_width, rgb_image.height / full_height), orientation
            )
    # ``_open_image`` already warned for a size above the per-decode limit, so the worker process need not warn again.
    pixel_limit = _pixel_limit(max_image_pixels)
    warned = pixel_limit is not None and full_width * full_height > pixel_limit
    return _decode_in_worker_process(source, draft_size, max_image_pixels, mode, warned=warned)


def _process_limit_below(max_image_pixels: int | None) -> int | None:
    """Return ``PIL.Image.MAX_IMAGE_PIXELS`` when ``max_image_pixels`` raises it, else ``None``.

    Pillow plugins may compare a size with that global limit while they open or load an image, so an image above it
    that ``max_image_pixels`` admits cannot be decoded in this process without raising the limit for every thread.

    Args:
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.

    Returns:
        The process limit, or ``None`` when ``max_image_pixels`` is ``None``, not above it, or the guard is disabled.

    Examples:
        >>> _process_limit_below(4 * Image.MAX_IMAGE_PIXELS) == Image.MAX_IMAGE_PIXELS
        True
        >>> _process_limit_below(None), _process_limit_below(1)
        (None, None)
    """
    process_limit = Image.MAX_IMAGE_PIXELS
    if max_image_pixels is None or process_limit is None or max_image_pixels <= process_limit:
        return None
    return process_limit


def _jpeg_header_size(stream: IO[bytes]) -> tuple[int, int] | None:
    """Read the stored width and height without constructing Pillow's JPEG or MPO plugin.

    Args:
        stream: Seekable JPEG stream with a verified start-of-image marker.

    Returns:
        Width and height from the start-of-frame segment, or ``None`` if the header ends before it.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="JPEG", progressive=True)
        >>> _jpeg_header_size(encoded)
        (4, 2)
    """
    stream.seek(len(_JPEG_SOI))
    while stream.read(1) == b"\xff":
        marker = stream.read(1)
        while marker == b"\xff":  # fill bytes before a marker
            marker = stream.read(1)
        if marker in (b"", b"\xd9", b"\xda"):  # EOF, end of image or start of scan
            break
        _, _, handler = JpegImagePlugin.MARKER[0xFF00 | marker[0]]
        if handler is None:  # standalone marker without a length
            continue
        (length,) = struct.unpack(">H", stream.read(2))
        if length < 2:
            break
        if handler is JpegImagePlugin.SOF:
            if length < 7:
                break
            height, width = struct.unpack(">xHH", stream.read(5))
            return int(width), int(height)
        stream.seek(length - 2, io.SEEK_CUR)
    return None


def _stored_size(stream: IO[bytes]) -> tuple[int, int] | None:
    """Read the stored width and height of a JPEG or TIFF without constructing a Pillow plugin.

    Both plugins can compare the size with the process limit while they open a file, so a size above a raised limit
    has to be known before that.

    Args:
        stream: Seekable binary stream holding the encoded bytes; it is put back at their start.

    Returns:
        Width and height before any EXIF turn, or ``None`` for another format or a header that cannot be read.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="TIFF")
        >>> _stored_size(encoded), encoded.tell()
        ((4, 2), 0)
        >>> _stored_size(io.BytesIO(b"not an image")) is None
        True
    """
    try:
        stream.seek(0)
        prefix = stream.read(16)
        if prefix.startswith(_JPEG_SOI):
            return _jpeg_header_size(stream)
        if prefix[:4] in TiffImagePlugin.PREFIXES:
            # BigTIFF (magic 43 in either byte order) uses a 16-byte header instead of eight bytes.
            directory = TiffImagePlugin.ImageFileDirectory_v2(prefix if 43 in prefix[2:4] else prefix[:8])
            stream.seek(directory.next)
            directory.load(stream)
            return int(directory[256]), int(directory[257])
    except (OSError, SyntaxError, IndexError, KeyError, TypeError, ValueError, OverflowError, struct.error):
        pass  # the decoder reports a damaged header
    finally:
        stream.seek(0)
    return None


def _checks_process_limit_on_open(source: Path | IO[bytes], process_limit: int) -> bool:
    """Decide whether opening the image under a raised pixel limit needs the worker.

    JPEG (including MPO) and TIFF plugins can check the frame size while opening. Read just enough of the header
    to keep frames within the process limit local. Leave damaged headers to the normal decoder for diagnosis.

    Args:
        source: Image file path, or a binary stream positioned at the start of the encoded bytes; it is put back there.
        process_limit: Pixel limit in the calling process.

    Returns:
        Whether to open the image in the worker before applying any size check here.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="GIF")
        >>> _checks_process_limit_on_open(encoded, 10), encoded.tell()
        (True, 0)
        >>> _checks_process_limit_on_open(io.BytesIO(b"\\x89PNG\\r\\n\\x1a\\n"), 10)
        False
    """
    if isinstance(source, Path):
        with source.open("rb") as stream:
            return _checks_process_limit_on_open(stream, process_limit)
    stored_size = _stored_size(source)
    if stored_size is not None:
        return stored_size[0] * stored_size[1] > process_limit
    prefix = source.read(16)
    source.seek(0)
    Image.init()
    for image_format in _FORMATS_CHECKING_LIMIT_ON_OPEN:
        _, accept = Image.OPEN.get(image_format, (None, None))
        accepted = accept is not None and accept(prefix)
        if accepted and not isinstance(accepted, str):
            return True
    return False


def _decode_in_worker_process(
    source: Path | IO[bytes], draft_size: int | None, max_image_pixels: int | None, mode: str, *, warned: bool
) -> tuple[Image.Image, tuple[float, float]]:
    """Decode an image in a separate Pillow process whose ``PIL.Image.MAX_IMAGE_PIXELS`` is ``max_image_pixels``.

    The pixels come back in stored order with the orientation the worker read, and are turned upright here, as
    :func:`_decode_with_pillow` turns the ones it decodes itself.

    Args:
        source: Image file path, or a binary stream holding the encoded bytes; it is read from the start.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.
        mode: PIL mode to decode to.
        warned: Whether the caller already issued the decompression-bomb warning for this image's size, so that the
            worker does not report it a second time.

    Returns:
        Decoded image and its horizontal/vertical decode scales.

    Raises:
        ValueError: If ``num_channels=4`` was requested and the image stores no fourth channel.
        OSError: If the file is missing, truncated, unidentifiable or corrupt.
        PIL.Image.DecompressionBombError: If the image has more than twice the effective pixel limit.
        RuntimeError: If the decoder process fails or returns an invalid response.

    Examples:
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="PNG")
        >>> _decode_in_worker_process(encoded, None, 100, "RGB", warned=False)[0].size
        (4, 2)
    """
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("_pillow_worker.py")),
        str(max_image_pixels),
        str(draft_size or 0),
        mode,
    ]
    command.append("allow" if warned else "strict")
    data = None
    if isinstance(source, Path):
        command.append(str(source))
    else:
        source.seek(0)
        data = source.read()
    while True:
        result = subprocess.run(command, input=data, capture_output=True, check=False)
        if result.returncode:
            raise RuntimeError(f"Pillow decoder process failed: {result.stderr.decode(errors='replace')}")
        header_bytes, separator, pixels = result.stdout.partition(b"\n")
        if not separator:
            raise RuntimeError("Pillow decoder process returned an invalid response")
        header = json.loads(header_bytes)
        if "warning" not in header:
            break
        warnings.warn(header["warning"], Image.DecompressionBombWarning, stacklevel=3)
        command[6] = "allow"
    if "error" in header:
        errors = {
            "DecompressionBombError": Image.DecompressionBombError,
            "UnidentifiedImageError": UnidentifiedImageError,
            # The worker already reports a corrupt file Pillow rejects while opening or loading as an ``OSError``
            # type; a ``SyntaxError`` from anywhere else is a corrupt file too.
            "SyntaxError": OSError,
            # Only the channel-count refusal of ``convert_image``, which must not pass for a corrupt file.
            "ValueError": ValueError,
        }
        error_type = errors.get(header["error"])
        if error_type is None:
            # Built-in ``OSError`` subclasses keep their type, so callers that catch ``OSError`` see them.
            builtin = getattr(builtins, header["error"], None)
            error_type = builtin if isinstance(builtin, type) and issubclass(builtin, OSError) else RuntimeError
        error = error_type(header["message"])
        if isinstance(error, OSError):
            # Kept so that callers can tell a process out of resources from an unreadable file.
            error.errno = header.get("errno")
        raise error
    warning_categories = {
        "DecompressionBombWarning": Image.DecompressionBombWarning,
        "RuntimeWarning": RuntimeWarning,
    }
    for message, category in header["warnings"]:
        warnings.warn(message, warning_categories.get(category, UserWarning), stacklevel=3)
    image = Image.frombytes(mode, tuple(header["size"]), pixels)
    return _upright_decode(image, tuple(header["scales"]), header["orientation"])


def _decode_with_simplejpeg(
    data: bytes, draft_size: int | None
) -> tuple[NDArray[np.uint8], tuple[float, float]] | None:
    """Decode JPEG bytes with ``simplejpeg``, or return ``None`` to leave them to Pillow.

    ``None`` when ``simplejpeg`` is not installed, when ``data`` does not start with a JPEG marker, when
    ``simplejpeg`` rejects it as corrupt or unsupported, so that Pillow decodes it or raises its usual error, or when
    the JPEG has an EXIF orientation other than 1: ``simplejpeg`` returns the pixels in stored order, and Pillow turns
    them upright. Images above the process limit also go to Pillow so the appropriate limit is applied before
    the JPEG plugin reads the orientation.

    Args:
        data: Encoded image bytes.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.

    Returns:
        Decoded ``(H, W, 3)`` uint8 RGB pixels and their horizontal/vertical decode scales, or ``None``.

    Examples:
        >>> _decode_with_simplejpeg(b"not a jpeg", draft_size=None) is None
        True
    """
    if simplejpeg is None or not data.startswith(_JPEG_SOI):
        return None
    try:
        header = simplejpeg.decode_jpeg_header(data)
        full_height, full_width = int(header[0]), int(header[1])
        if Image.MAX_IMAGE_PIXELS is not None and full_width * full_height > Image.MAX_IMAGE_PIXELS:
            return None
        if _jpeg_orientation(data) != 1:
            return None
        reduction = _jpeg_draft_reduction(full_width, full_height, draft_size)
        pixels = simplejpeg.decode_jpeg(
            data,
            colorspace="RGB",
            min_height=-(-full_height // reduction),
            min_width=-(-full_width // reduction),
        )
    except ValueError:
        return None  # corrupt or unsupported JPEG: let Pillow decode it or raise its usual error
    return pixels, (pixels.shape[1] / full_width, pixels.shape[0] / full_height)


def _read_simplejpeg_candidate(path: Path) -> bytes | None:
    """Return the file's bytes when ``simplejpeg`` is installed and the file starts with a JPEG marker, else ``None``.

    The marker decides, not the extension, so a mislabelled file still reaches the decoder that can read it. Without
    ``simplejpeg`` nothing is read here, and Pillow streams the file itself.

    Args:
        path: Image file to inspect.

    Returns:
        The encoded bytes for :func:`_decode_with_simplejpeg`, or ``None`` when the file is Pillow's to decode.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     png_path = Path(tmp) / "img.png"
        ...     Image.new("RGB", (4, 4)).save(png_path)
        ...     _read_simplejpeg_candidate(png_path) is None
        True
    """
    if simplejpeg is None:
        return None
    with path.open("rb") as encoded:
        if encoded.read(len(_JPEG_SOI)) != _JPEG_SOI:
            return None
        encoded.seek(0)
        return encoded.read()


def decode_image(
    path: Path, draft_size: int | None = None, num_channels: int = 3
) -> tuple[NDArray[np.uint8], tuple[float, float]]:
    """Decode an image file to RGB, optionally downscaling during the JPEG discrete cosine transform (DCT) decode.

    JPEG files go through ``simplejpeg`` (libjpeg-turbo straight into a NumPy buffer) when it is installed.  Its
    output matches Pillow's to within decoder rounding: both wrap libjpeg-turbo, but the two packages can bundle
    different builds, which can introduce small rounding differences.  Everything else falls back to Pillow and
    copies its image into an array: non-JPEG files, a missing ``simplejpeg``, and any JPEG it rejects, so error
    behavior does not depend on the optional package either. JPEGs whose full-size header dimensions exceed
    ``PIL.Image.MAX_IMAGE_PIXELS`` go to Pillow for its decompression-bomb warning or error.

    Returning an array rather than a PIL image lets a caller that wants an array skip a round trip, which is where the
    speedup lands: 1.3-1.8x over Pillow at the decode stage for array consumers such as ``_LazyYoloDetectionDataset``,
    varying with image size and with how much high-frequency detail the JPEG carries.

    When ``draft_size`` is set, both decoders apply the same power-of-two reduction ``PIL.Image.draft`` would choose to
    keep the image at least ``draft_size`` on both axes; it is a no-op for non-JPEG files.

    Pixels come back upright for the file's EXIF orientation, the way viewers and annotation tools show a photo and
    therefore the frame its labels were drawn in. ``simplejpeg`` cannot turn a JPEG, so one whose orientation is not 1
    goes to Pillow; the decode scales are reported for the upright axes.

    ``RFDETR.predict()`` does not use this function for local files:
    ``rfdetr._prediction.decode._decode_local_image`` decodes them with torchvision, a core dependency, straight
    into the CHW tensor inference consumes, because ``simplejpeg`` is only installed with the ``[train]`` extra and
    this function returns HWC NumPy arrays.

    Args:
        path: Image file to decode.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.
        num_channels: Input channel count of the model.  ``3`` (the default) decodes to RGB, ``1`` to grayscale and
            ``4`` to RGBA, which requires the image to store a fourth channel.

    Returns:
        Decoded ``(H, W, 3)`` uint8 RGB pixels and their horizontal/vertical decode scales, both ``1.0`` when the
        decoder did not reduce.  ``(H, W)`` for ``num_channels=1`` and ``(H, W, 4)`` for ``num_channels=4``.

    Raises:
        PIL.Image.DecompressionBombError: If the image has more than twice the effective pixel limit.
        ValueError: If image files cannot supply *num_channels* channels, or this one stores no fourth channel.
    """
    # ``simplejpeg`` is the RGB fast path; other channel counts are Pillow's.
    data = _read_simplejpeg_candidate(path) if num_channels == 3 else None
    if data is not None:
        return decode_image_bytes(data, draft_size)
    image, scales = _decode_with_pillow(path, draft_size, num_channels=num_channels)
    return np.array(image), scales


def decode_image_bytes(
    data: bytes, draft_size: int | None = None, num_channels: int = 3
) -> tuple[NDArray[np.uint8], tuple[float, float]]:
    """Decode encoded image bytes to RGB, optionally downscaling during the JPEG DCT (discrete cosine transform) decode.

    Holds the decoder policy :func:`decode_image` applies to encoded bytes already in memory; :func:`decode_image`
    routes JPEG files through it, and :func:`decode_pil_image_bytes` is its counterpart that returns a PIL image.

    Args:
        data: Encoded image bytes.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.
        num_channels: Input channel count of the model.  ``3`` (the default) decodes to RGB, ``1`` to grayscale and
            ``4`` to RGBA, which requires the image to store a fourth channel.

    Returns:
        Decoded ``(H, W, 3)`` uint8 RGB pixels and their horizontal/vertical decode scales, both ``1.0`` when the
        decoder did not reduce.  ``(H, W)`` for ``num_channels=1`` and ``(H, W, 4)`` for ``num_channels=4``.

    Raises:
        PIL.Image.DecompressionBombError: If the image has more than twice the effective pixel limit.
        ValueError: If image files cannot supply *num_channels* channels, or this one stores no fourth channel.
    """
    decoded = _decode_with_simplejpeg(data, draft_size) if num_channels == 3 else None
    if decoded is not None:
        return decoded
    image, scales = _decode_with_pillow(io.BytesIO(data), draft_size, num_channels=num_channels)
    return np.array(image), scales


def decode_pil_image(
    path: Path, draft_size: int | None = None, max_image_pixels: int | None = None, num_channels: int = 3
) -> tuple[Image.Image, tuple[float, float]]:
    """Decode an image file to an RGB PIL image under the same decoder policy as :func:`decode_image`.

    For readers whose transforms take a PIL image, such as ``CocoDetection``.  A JPEG that ``simplejpeg`` decodes is
    wrapped with ``Image.fromarray``; everything Pillow decodes is returned as Pillow produced it, without the copy
    into an array and back that :func:`decode_image` plus ``Image.fromarray`` would make.  Pixels and decode scales are
    the ones :func:`decode_image` returns for the same file.  The default Albumentations CPU training wrapper still
    round-trips a decoded JPEG through its own ``np.array``/``Image.fromarray`` pair on top of this, independent of
    this policy.  The returned image's ``info`` dict is populated only when Pillow decoded it; a JPEG that
    ``simplejpeg`` decoded goes through ``Image.fromarray``, which always starts with an empty ``info``, so ``info``
    is not part of this function's contract.

    Args:
        path: Image file to decode.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.
        max_image_pixels: Decompression-bomb limit for this image, used when it is higher than
            ``PIL.Image.MAX_IMAGE_PIXELS``, which is left unchanged.  ``None`` (the default) applies Pillow's limit.
        num_channels: Input channel count of the model.  ``3`` (the default) decodes to RGB, ``1`` to grayscale and
            ``4`` to RGBA, which requires the image to store a fourth channel.

    Returns:
        Decoded image (RGB by default) and its horizontal/vertical decode scales, both ``1.0`` when the decoder did
        not reduce.

    Raises:
        PIL.Image.DecompressionBombError: If the image has more than twice the effective pixel limit.
        ValueError: If image files cannot supply *num_channels* channels, or this one stores no fourth channel.
    """
    data = _read_simplejpeg_candidate(path) if num_channels == 3 else None
    if data is not None:
        return decode_pil_image_bytes(data, draft_size, max_image_pixels)
    return _decode_with_pillow(path, draft_size, max_image_pixels, num_channels)


def decode_pil_image_bytes(
    data: bytes, draft_size: int | None = None, max_image_pixels: int | None = None, num_channels: int = 3
) -> tuple[Image.Image, tuple[float, float]]:
    """Decode encoded image bytes to an RGB PIL image under the same decoder policy as :func:`decode_image_bytes`.

    The in-memory counterpart of :func:`decode_pil_image`, for readers such as the WebDataset loader that hold a shard
    member's bytes and feed PIL-based transforms.  As in :func:`decode_pil_image`, the returned image's ``info`` dict
    is populated only when Pillow decoded it, not when ``simplejpeg`` did (``Image.fromarray`` starts with an empty
    ``info``); ``info`` is not part of this function's contract.

    Args:
        data: Encoded image bytes.
        draft_size: Smallest extent the caller can consume without upscaling, or ``None`` for full resolution.
        max_image_pixels: Decompression-bomb limit for this image, used when it is higher than
            ``PIL.Image.MAX_IMAGE_PIXELS``, which is left unchanged.  ``None`` (the default) applies Pillow's limit.
        num_channels: Input channel count of the model.  ``3`` (the default) decodes to RGB, ``1`` to grayscale and
            ``4`` to RGBA, which requires the image to store a fourth channel.

    Returns:
        Decoded image (RGB by default) and its horizontal/vertical decode scales, both ``1.0`` when the decoder did
        not reduce.

    Raises:
        PIL.Image.DecompressionBombError: If the image has more than twice the effective pixel limit.
        ValueError: If image files cannot supply *num_channels* channels, or this one stores no fourth channel.
    """
    decoded = _decode_with_simplejpeg(data, draft_size) if num_channels == 3 else None
    if decoded is not None:
        pixels, scales = decoded
        return Image.fromarray(pixels), scales
    return _decode_with_pillow(io.BytesIO(data), draft_size, max_image_pixels, num_channels)


class _KnownUnreadableImageError(OSError):
    """Raised by an image read that is known to fail on every attempt, such as a file found unreadable earlier.

    :func:`read_image_with_retries` raises it at once, with no retry, pause or warning, because a retry could only fail
    again.  It is still an ``OSError``, so :func:`read_image_or_substitute` replaces the sample as for any other
    unreadable image.

    Examples:
        >>> isinstance(_KnownUnreadableImageError("image header was unreadable"), OSError)
        True
    """


def _is_process_resource_error(error: OSError) -> bool:
    """Return whether ``error`` reports this process out of a resource, which says nothing about the file being read.

    Opening a file with no file descriptor left, or starting the decoder process with no memory or process slot left,
    raises an ``OSError`` like an unreadable file does; only its ``errno`` tells them apart.

    Args:
        error: The error a read raised.

    Returns:
        ``True`` when its ``errno`` is one of ``_PROCESS_RESOURCE_ERRNOS``.

    Examples:
        >>> _is_process_resource_error(OSError(errno.EMFILE, "Too many open files"))
        True
        >>> _is_process_resource_error(OSError("image file is truncated"))
        False
    """
    return error.errno in _PROCESS_RESOURCE_ERRNOS


def read_image_with_retries(read: Callable[[], _T], path: str | Path) -> _T:
    """Call ``read`` up to ``_IMAGE_READ_ATTEMPTS`` times, pausing longer after each ``OSError``.

    Each failed attempt is logged as a warning naming ``path``.  Exceptions other than ``OSError`` propagate from the
    first attempt, and so does a :class:`_KnownUnreadableImageError`, without a warning.

    Args:
        read: Reads an image, or its header, from ``path``.
        path: The file ``read`` reads, for log messages.

    Returns:
        What ``read`` returned on its first successful attempt.

    Raises:
        OSError: The last attempt's error, if every attempt failed, or the first one if it is a
            :class:`_KnownUnreadableImageError`.

    Examples:
        >>> read_image_with_retries(lambda: "pixels", "image.jpg")
        'pixels'
    """
    attempt = 1
    while True:
        try:
            return read()
        except _KnownUnreadableImageError:
            raise
        except OSError as exc:
            logger.warning("Could not read image %s (attempt %d of %d): %s", path, attempt, _IMAGE_READ_ATTEMPTS, exc)
            if attempt == _IMAGE_READ_ATTEMPTS:
                raise
        time.sleep(_IMAGE_READ_BACKOFF_SECONDS * attempt)
        attempt += 1


def _first_readable(
    read: Callable[[int], _T], candidates: list[int], path_of: Callable[[int], str | Path], errors: dict[int, OSError]
) -> tuple[int, _T] | None:
    """Read each candidate sample once, in order, and return the first that reads.

    Each failed read is logged at debug level, naming the file, and recorded in ``errors``.

    Args:
        read: Reads the image of the sample at a dataset index.
        candidates: Dataset indices to try, in order.
        path_of: Returns the image path of the sample at a dataset index, for log messages.
        errors: Receives the error of each candidate whose read failed, keyed by its index.

    Returns:
        The first readable candidate and what ``read`` returned for it, or ``None`` when every candidate failed.

    Raises:
        OSError: A candidate's error that reports this process out of a resource (see
            :func:`_is_process_resource_error`), at once: it does not make the candidate unreadable.

    Examples:
        >>> errors = {}
        >>> _first_readable(lambda i: f"pixels-{i}", [4, 5], lambda i: f"{i}.jpg", errors), errors
        ((4, 'pixels-4'), {})
    """
    for candidate in candidates:
        try:
            return candidate, read(candidate)
        except OSError as exc:
            if _is_process_resource_error(exc):
                raise
            logger.debug("Substitute image %s (sample %d) is unreadable too: %s", path_of(candidate), candidate, exc)
            errors[candidate] = exc
    return None


def _describe_errors(errors: dict[int, OSError]) -> str:
    """Return the distinct errors among ``errors``, each with its type, in the order they were first recorded.

    Args:
        errors: Errors keyed by the dataset index whose read raised them.

    Returns:
        The distinct ``"<type>: <message>"`` descriptions, joined with ``"; "``.

    Examples:
        >>> _describe_errors({4: OSError("image file is truncated"), 5: OSError("image file is truncated")})
        'OSError: image file is truncated'
        >>> _describe_errors({4: FileNotFoundError("gone"), 5: OSError("image file is truncated")})
        'FileNotFoundError: gone; OSError: image file is truncated'
    """
    return "; ".join(dict.fromkeys(f"{type(error).__name__}: {error}" for error in errors.values()))


def read_image_or_substitute(
    read: Callable[[int], _T], index: int, num_samples: int, path_of: Callable[[int], str | Path]
) -> tuple[int, _T]:
    """Read the image of one dataset sample, retrying a failed read and then falling back to a later sample.

    Only ``OSError`` counts as a failed read: a missing file, an I/O error, and the truncated, unidentifiable or corrupt
    file errors the decoders raise (``PIL.UnidentifiedImageError`` is an ``OSError``, and the decoders of this module
    re-raise the ``SyntaxError`` or ``ValueError`` Pillow reports for some corrupt files as one).  A decoder process
    that crashes raises ``RuntimeError``, which is not a failed read.  Every other exception propagates from
    the first attempt.  A failed read is repeated up to ``_IMAGE_READ_ATTEMPTS`` times with a growing pause, each
    failure logged as a warning naming the file.  If every attempt fails, the following samples, wrapping around the end
    of the dataset, are read once each until one succeeds, and one error naming the unreadable file and the sample used
    instead is logged.  If none succeeds, which a storage stall longer than the retries also causes, the process pauses
    once more, as long as the last retry pause, and reads the requested sample once more: if it now reads, it is
    returned and no error is logged; otherwise the same substitutes are read once more.  A read whose error is a
    :class:`_KnownUnreadableImageError` is not repeated, and no pause is made when every read failed that way.  Each
    failed read of a substitute is logged at debug level, and the error raised when none succeeds lists their distinct
    errors.  The caller must load the annotations of the returned index, so the image and its targets stay consistent
    and the dataset keeps its length.  At most ``_MAX_SUBSTITUTIONS`` samples are tried.

    An ``OSError`` that reports this process out of file descriptors, memory or processes (see
    :func:`_is_process_resource_error`) says nothing about the file: the requested sample is retried as for any failed
    read, but no sample is substituted or reported unreadable for it, and the error itself is raised.

    Args:
        read: Reads the image of the sample at a dataset index.
        index: Dataset index of the requested sample.
        num_samples: Number of samples in the dataset.
        path_of: Returns the image path of the sample at a dataset index, for log and error messages.

    Returns:
        The index of the sample that was read, equal to ``index`` unless a substitution happened, and what ``read``
        returned for it.

    Raises:
        RuntimeError: If the requested image and every substitute tried are unreadable, which means the dataset or the
            filesystem holding it is broken, not a single file, or that its storage stayed unavailable through every
            retry.
        OSError: The error of a read that ran out of a process resource, after the retries for the requested sample and
            at once for a substitute.

    Examples:
        >>> read_image_or_substitute(lambda i: f"pixels-{i}", 3, 10, lambda i: f"{i}.jpg")
        (3, 'pixels-3')
    """
    try:
        return index, read_image_with_retries(lambda: read(index), path_of(index))
    except OSError as exc:
        if _is_process_resource_error(exc):
            raise
        failure = exc

    candidates = [(index + step) % num_samples for step in range(1, min(_MAX_SUBSTITUTIONS, num_samples - 1) + 1)]
    errors: dict[int, OSError] = {}
    substitute = _first_readable(read, candidates, path_of, errors)
    if substitute is None:
        # Storage that stalls for longer than the retries above fails every candidate as well, so pause once more, for
        # the longest retry pause, before judging the dataset broken.  The stall that failed the candidates failed the
        # requested sample too, so it is read again first.  A known-unreadable read cannot recover.
        requested_recoverable = not isinstance(failure, _KnownUnreadableImageError)
        recoverable = [
            candidate for candidate in candidates if not isinstance(errors[candidate], _KnownUnreadableImageError)
        ]
        if requested_recoverable or recoverable:
            time.sleep(_IMAGE_READ_BACKOFF_SECONDS * (_IMAGE_READ_ATTEMPTS - 1))
            if requested_recoverable:
                try:
                    return index, read(index)
                except OSError as exc:
                    if _is_process_resource_error(exc):
                        raise
                    # Kept out of ``errors``, which lists the samples tried in place of this one.
                    logger.debug("Image %s (sample %d) is still unreadable: %s", path_of(index), index, exc)
            substitute = _first_readable(read, recoverable, path_of, errors)
    if substitute is None:
        # Logged at debug level only, so the candidates' errors are kept here, where they cannot be recovered later.
        tried = f" The samples tried in its place failed with: {_describe_errors(errors)}." if errors else ""
        raise RuntimeError(
            f"{len(candidates) + 1} consecutive samples were unreadable starting at sample {index} "
            f"({path_of(index)}): {failure}.{tried} The dataset or the filesystem holding it is broken, not a single "
            "file, or the storage holding it stayed unavailable through every retry, as in a sustained outage. Check "
            "that the files are present and readable before training again."
        ) from failure

    candidate, result = substitute
    logger.error(
        "Image %s (sample %d) is unreadable: %s. Using sample %d (%s) in its place.",
        path_of(index),
        index,
        failure,
        candidate,
        path_of(candidate),
    )
    return candidate, result


def _boxes_fit_only_turned(annotations: Iterable[Mapping[str, Any]], size: tuple[float, float]) -> bool:
    """Return whether COCO boxes run past an image of ``size`` but fit it with its width and height swapped.

    Args:
        annotations: COCO annotations whose ``bbox`` is ``[x, y, width, height]`` in the pixels of the image.
        size: Width and height of the decoded image.

    Returns:
        ``True`` when some box runs more than ``_BOX_OVERRUN_TOLERANCE`` past the image and every box fits the image
        turned a quarter; ``False`` otherwise, including when there are no boxes or a ``bbox`` is not four numbers.

    Examples:
        >>> _boxes_fit_only_turned([{"bbox": [90, 5, 50, 20]}], (100, 160))
        True
        >>> _boxes_fit_only_turned([{"bbox": [10, 5, 50, 20]}], (100, 160))
        False
        >>> _boxes_fit_only_turned([{"bbox": [90, 5, 50, 120]}], (100, 160))
        False
    """
    width, height = size
    right = bottom = 0.0
    for annotation in annotations:
        try:
            x, y, box_width, box_height = (float(value) for value in annotation["bbox"])
        except (KeyError, TypeError, ValueError):
            return False  # a malformed box is ConvertCoco's to report
        right = max(right, x + box_width)
        bottom = max(bottom, y + box_height)
    overruns = right > width + _BOX_OVERRUN_TOLERANCE or bottom > height + _BOX_OVERRUN_TOLERANCE
    fits_turned = right <= height + _BOX_OVERRUN_TOLERANCE and bottom <= width + _BOX_OVERRUN_TOLERANCE
    return overruns and fits_turned


def _turned_a_quarter(source: Path | bytes, size: tuple[int, int], max_image_pixels: int | None) -> bool:
    """Return whether the decoders turn this image a quarter for its EXIF orientation, reading only its header.

    A JPEG or TIFF above the process limit that ``max_image_pixels`` admits cannot be opened here, because its plugin
    may reject it.  Its stored size is compared with the upright one instead: a quarter turn swaps the longer side.

    Args:
        source: Image file path, or the encoded bytes.
        size: Width and height of the upright image, which is not square.
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.

    Returns:
        ``True`` for orientations 5 to 8; ``False`` otherwise, and when the header cannot be read.

    Examples:
        >>> exif = Image.Exif()
        >>> exif[0x0112] = 6
        >>> encoded = io.BytesIO()
        >>> Image.new("RGB", (4, 2)).save(encoded, format="JPEG", exif=exif.tobytes())
        >>> _turned_a_quarter(encoded.getvalue(), (2, 4), max_image_pixels=None)
        True
        >>> _turned_a_quarter(b"not an image", (2, 4), max_image_pixels=None)
        False
    """
    process_limit = _process_limit_below(max_image_pixels)
    try:
        if process_limit is not None:
            with io.BytesIO(source) if isinstance(source, bytes) else source.open("rb") as encoded:
                stored_size = _stored_size(encoded)
            if stored_size is not None and stored_size[0] * stored_size[1] > process_limit:
                return (stored_size[0] > stored_size[1]) != (size[0] > size[1])
        with _open_image(io.BytesIO(source) if isinstance(source, bytes) else source, max_image_pixels) as header:
            # Pillow turns a TIFF itself, so its orientation is not one still to apply, but the decode turned it.
            return swaps_axes(exif_orientation(header)) or swaps_axes(tiff_orientation(header))
    except (OSError, ValueError, Image.DecompressionBombError):
        return False  # the decode already read this file; a header that fails now gives no evidence either way


def _warn_if_labels_follow_stored_pixels(
    source: Path | bytes,
    annotations: Iterable[Mapping[str, Any]],
    size: tuple[int, int],
    *,
    label: str,
    max_image_pixels: int | None = None,
) -> bool:
    """Warn when COCO boxes fit a quarter-turned photo only as its file stores the pixels, not upright.

    The decoders return a photo upright for its EXIF orientation, the frame viewers and annotation tools show.  Labels
    drawn on the stored pixels instead, by a tool that ignores the tag or as pseudo-labels from ``predict()`` of an
    rfdetr release that did not turn photos, miss their objects.  A box that runs past the upright image but fits it
    with the axes swapped is the visible sign; the header is read only then, so a sample without that sign costs one
    pass over its boxes.  A square photo, and boxes that fit both frames, give no sign and are not reported.

    Readers call this once per sample until it returns ``True``, so it warns once per dataset object: once per
    DataLoader worker process, whose copy of the dataset keeps its own record.

    Args:
        source: Image file path, or the encoded bytes.
        annotations: The sample's COCO annotations, in the pixels of the full-resolution upright image.
        size: Width and height of the upright image at full resolution, before any draft reduction: a draft rounds
            each axis up on its own, which can move a box on the stored edge past the tolerance once it is scaled.
        label: How the warning names the image.
        max_image_pixels: Per-decode limit, see :func:`_pixel_limit`.

    Returns:
        Whether it warned.

    Examples:
        >>> _warn_if_labels_follow_stored_pixels(b"", [{"bbox": [1, 2, 3, 4]}], (100, 160), label="photo.jpg")
        False
    """
    if not _boxes_fit_only_turned(annotations, size) or not _turned_a_quarter(source, size, max_image_pixels):
        return False
    warnings.warn(
        f"{label}: its EXIF orientation turns it a quarter, and its boxes fit the photo only as the file stores the "
        "pixels, not upright. RF-DETR reads such photos upright, as viewers and annotation tools show them, so labels "
        "drawn on the stored pixels (for example pseudo-labels from predict() of an earlier rfdetr release) miss "
        "their objects. Regenerate or convert the labels on the upright photos, or remove the orientation metadata "
        "from the image files so that they are read as stored.",
        UserWarning,
        stacklevel=2,
    )
    return True
