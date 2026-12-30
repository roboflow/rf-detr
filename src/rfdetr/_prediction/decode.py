# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Decoding of image files into tensors for prediction, on the CPU and with nvjpeg."""

from __future__ import annotations

import functools
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image, JpegImagePlugin

from rfdetr.utilities.exif import exif_orientation, upright_image
from rfdetr.utilities.logger import get_logger

logger = get_logger()


try:
    # torchvision 0.29 deprecated these codecs for removal in favour of TorchCodec. Once they are gone, local files
    # passed to predict() decode through Pillow instead of ``import rfdetr`` failing.
    from torchvision.io import ImageReadMode, decode_image, decode_jpeg

    _IS_TORCHVISION_IMAGE_DECODE_AVAILABLE = True
except ImportError:
    _IS_TORCHVISION_IMAGE_DECODE_AVAILABLE = False


def _tensor_to_source_array(image: torch.Tensor) -> np.ndarray[Any, Any]:
    """Convert a normalized CHW tensor into the uint8 HWC source-image representation.

    For a CUDA tensor in ``float16``/``float32``/``float64`` with every dimension greater than one, the
    multiply-then-truncate cast runs on-device before the (now ``uint8``) transfer; every other input,
    including CPU tensors and CUDA tensors of another dtype such as ``bfloat16``, keeps the previous
    NumPy-side conversion, with ``bfloat16`` widened to ``float32`` first because NumPy has no such type.
    NaN pixels convert successfully on both paths, but only the NumPy-side path
    emits an incidental invalid-cast ``RuntimeWarning`` for them; the on-device path does not.

    Args:
        image: Source tensor in channel-first layout.

    Returns:
        The writable, owning NumPy array stored in prediction metadata.

    Examples:
        >>> source = _tensor_to_source_array(torch.zeros(3, 2, 2))
        >>> source.shape
        (2, 2, 3)
    """
    source_view = image.permute(1, 2, 0)
    if (
        image.device.type == "cuda"
        and image.dtype in (torch.float16, torch.float32, torch.float64)
        and all(size > 1 for size in image.shape)
    ):
        # Preserve the existing multiply-then-truncate result, but transfer one byte per channel instead of a
        # floating-point image before NumPy performs the same conversion on the host.
        # ``copy(order="K")`` retains NumPy ownership and the channel-major strides produced by the existing cast.
        # NumPy types ``ndarray.copy`` as ``Any``, so ``asarray`` restores the element type; it returns the very
        # same object for an ndarray, keeping the copy's ownership, writability, and strides untouched.
        return np.asarray(source_view.mul(255).to(torch.uint8).cpu().numpy().copy(order="K"))
    source_view = source_view.cpu()
    if source_view.dtype == torch.bfloat16:
        # NumPy has no bfloat16 type, so widen on the host before the conversion below.
        source_view = source_view.float()
    source_array: np.ndarray[Any, Any] = (source_view.numpy() * 255).astype(np.uint8)
    return source_array


def _uint8_image_to_chw_view(image: np.ndarray[Any, Any]) -> torch.Tensor:
    """Return a zero-copy ``uint8`` CHW *view* of a 2-D/3-D HWC image array.

    This is the layout half of ``torchvision.transforms.functional.to_tensor``; the dtype half is
    :func:`_uint8_chw_to_float`. Splitting them lets :meth:`RFDETR.predict` send the
    1-byte-per-channel storage across the host-to-device boundary and widen it on the accelerator,
    instead of widening it 4x on the host and transferring that.

    Args:
        image: A ``(H, W)`` grayscale or ``(H, W, C)`` HWC ``uint8`` array without negative strides, which
            ``torch.from_numpy`` rejects. :meth:`RFDETR.predict` copies such arrays before calling this.

    Returns:
        A ``(C, H, W)`` ``uint8`` tensor sharing *image*'s storage.

    Examples:
        >>> arr = np.zeros((2, 2, 3), dtype=np.uint8)
        >>> _uint8_image_to_chw_view(arr).shape
        torch.Size([3, 2, 2])
    """
    if image.ndim == 2:
        image = image[:, :, None]
    return torch.from_numpy(image.transpose((2, 0, 1)))


#: Byte offset of the bit depth in a PNG file: the 8-byte signature, then the IHDR chunk's length, type, width and
#: height (4 bytes each).
_PNG_BIT_DEPTH_OFFSET = 24


#: Pillow's chroma subsampling codes for the JPEG files the GPU may decode: 4:4:4, 4:2:2 and 4:2:0.
_GPU_JPEG_SAMPLINGS = frozenset({0, 1, 2})


#: Whether the GPU decode gave the CPU decoder's exact pixels for this process's first JPEG of each (CUDA device index,
#: chroma subsampling). nvjpeg picks a hardware or a CUDA decoder by GPU, so the comparison runs once per process and
#: device, not once per release. ``False`` sends every later JPEG of that kind back to the CPU decoder. Two threads may
#: both run the first comparison; both then record the same result.
_GPU_JPEG_MATCHES: dict[tuple[int | None, int], bool] = {}


#: The stream each CUDA device index decodes JPEG files on, used for nothing else; see :func:`_decode_on_own_stream`.
_GPU_JPEG_STREAMS: dict[int | None, torch.cuda.Stream] = {}


@dataclass(frozen=True)
class _EncodedJpeg:
    """A JPEG file read and header-checked ahead of its batch, left for the GPU to decode with the rest of the batch.

    Attributes:
        data: The file's bytes, as the one-dimensional ``uint8`` CPU tensor :func:`~torchvision.io.decode_jpeg` reads.
        sampling: Its chroma subsampling, as Pillow reports it; one of :data:`_GPU_JPEG_SAMPLINGS`.
    """

    data: torch.Tensor
    sampling: int


def _decodes_on_gpu(header: Image.Image, device: torch.device) -> bool:
    """Tell whether a JPEG file's header lets the GPU decode it to the pixels the CPU decoder gives.

    Only baseline colour JPEGs with 4:4:4, 4:2:2 or 4:2:0 chroma qualify. Grayscale, CMYK and RGB-coded Adobe files
    convert colour in steps nvjpeg need not share with libjpeg, and progressive files take nvjpeg's slower
    host-assisted decoder. A kind that :data:`_GPU_JPEG_MATCHES` records as differing on ``device`` stays on the CPU.

    Args:
        header: The file, opened by Pillow; only its header has been read.
        device: The CUDA device that would decode it.

    Returns:
        Whether to leave the file encoded for :func:`_decode_jpegs_on_gpu`.

    Examples:
        >>> buffer = io.BytesIO()
        >>> Image.new("RGB", (16, 16)).save(buffer, "JPEG")
        >>> _decodes_on_gpu(Image.open(buffer), torch.device("cuda", 0))
        True
        >>> Image.new("RGB", (16, 16)).save(buffer := io.BytesIO(), "JPEG", progressive=True)
        >>> _decodes_on_gpu(Image.open(buffer), torch.device("cuda", 0))
        False
    """
    if header.format != "JPEG" or header.mode != "RGB" or header.info.get("progressive"):
        return False
    # An Adobe marker with transform 0 means the components are R, G and B, not Y, Cb and Cr.
    if header.info.get("adobe_transform") == 0:
        return False
    sampling = JpegImagePlugin.get_sampling(header)
    return sampling in _GPU_JPEG_SAMPLINGS and _GPU_JPEG_MATCHES.get((device.index, sampling), True)


def _decode_on_cpu(data: torch.Tensor) -> torch.Tensor | None:
    """Decode a JPEG or PNG file's bytes into RGB ``uint8`` CHW storage on the CPU.

    Args:
        data: The file's bytes, as a one-dimensional ``uint8`` CPU tensor.

    Returns:
        The decoded image, or ``None`` when the caller should open the file with Pillow.

    Examples:
        >>> buffer = io.BytesIO()
        >>> Image.new("RGB", (5, 3), (10, 20, 30)).save(buffer, "PNG")
        >>> _decode_on_cpu(torch.frombuffer(buffer.getbuffer(), dtype=torch.uint8)).shape
        torch.Size([3, 3, 5])
    """
    try:
        decoded = decode_image(data, mode=ImageReadMode.RGB)
    except (RuntimeError, DeprecationWarning, AttributeError):
        # torchvision raises RuntimeError for bytes it cannot decode, and torch raises AttributeError when the image
        # operators were not loaded. torchvision 0.29+ also warns on every call that its codecs are deprecated, which
        # ``-W error`` turns into a raised DeprecationWarning.
        return None
    # Only 8-bit data may reach the uint8 widening in predict(); any other decode stays on the compatibility path.
    return decoded if decoded.dtype == torch.uint8 else None


def _decode_one_on_gpu(item: _EncodedJpeg, device: torch.device) -> torch.Tensor | None:
    """Decode one encoded JPEG file on the GPU, or return ``None`` when nvjpeg refuses it.

    Args:
        item: A file :func:`_decode_local_image` left encoded.
        device: The CUDA device to decode on.

    Returns:
        Its RGB ``uint8`` CHW image on ``device``, or ``None``.
    """
    try:
        return cast("torch.Tensor", decode_jpeg(item.data, mode=ImageReadMode.RGB, device=device))
    except (RuntimeError, DeprecationWarning, AttributeError):
        return None


def _decode_with_nvjpeg(encoded: list[_EncodedJpeg], device: torch.device) -> list[torch.Tensor | None]:
    """Decode files with nvjpeg in one call, or one at a time when that call fails.

    Args:
        encoded: Files :func:`_decode_local_image` left encoded.
        device: The CUDA device to decode on.

    Returns:
        For each file, in order, its RGB ``uint8`` CHW image on ``device``, or ``None`` when nvjpeg refused it.
    """
    try:
        return list(decode_jpeg([item.data for item in encoded], mode=ImageReadMode.RGB, device=device))
    except (RuntimeError, DeprecationWarning, AttributeError):
        # nvjpeg returns nothing when one file fails, so decode them one at a time: a corrupt file then falls back
        # alone.
        return [_decode_one_on_gpu(item, device) for item in encoded]


def _decode_on_own_stream(encoded: list[_EncodedJpeg], device: torch.device) -> list[torch.Tensor | None]:
    """Run :func:`_decode_with_nvjpeg` on a stream of its own and hand its images to the caller's current stream.

    torchvision allocates nvjpeg's outputs on the caller's current stream but writes them from a stream of its own
    that does not wait for the caller's. The allocator can then hand it memory the current stream has freed but still
    reads, such as the input of a forward pass still running, and the decode overwrites it. Allocated on a stream that
    runs nothing else, the outputs share no memory with work queued on the current stream; that stream then waits for
    the decode, and each output stays allocated until the current stream's work queued before its release is done.
    Only torchvision allocates on that stream, and it waits for its own earlier writes before writing again, so writes
    an nvjpeg error leaves queued land in memory nothing else reads.

    Args:
        encoded: Files :func:`_decode_local_image` left encoded.
        device: The CUDA device to decode on.

    Returns:
        For each file, in order, its RGB ``uint8`` CHW image on ``device``, or ``None`` when nvjpeg refused it.
    """
    consumer = torch.cuda.current_stream(device)
    decode_stream = _GPU_JPEG_STREAMS.get(device.index)
    if decode_stream is None:
        decode_stream = _GPU_JPEG_STREAMS.setdefault(device.index, torch.cuda.Stream(device))  # type: ignore[no-untyped-call]
    with torch.cuda.stream(decode_stream):
        decoded = _decode_with_nvjpeg(encoded, device)
    consumer.wait_stream(decode_stream)
    for image in decoded:
        if image is not None:
            image.record_stream(consumer)
    return decoded


def _decode_jpegs_on_gpu(encoded: list[_EncodedJpeg], device: torch.device) -> list[torch.Tensor | None]:
    """Decode a batch's encoded JPEG files on the GPU in one nvjpeg call, keeping the CPU decoder's pixels.

    The first file of each chroma subsampling on ``device`` is also decoded on the CPU and compared, and the result is
    recorded in :data:`_GPU_JPEG_MATCHES`; files of a kind that differs decode on the CPU, now and ahead of later
    batches. A file nvjpeg refuses (a corrupt file the CPU decoder tolerates) decodes on the CPU alone. When nvjpeg
    refuses every file of a batch (a torchvision without nvjpeg), their kinds go back to the CPU as well.

    Args:
        encoded: Files :func:`_decode_local_image` left encoded.
        device: The CUDA device to decode on.

    Returns:
        For each file, in order, its RGB ``uint8`` CHW image on ``device``, or on the CPU when it decoded there, or
        ``None`` when the caller should open it with Pillow.
    """
    decoded = _decode_on_own_stream(encoded, device)
    if all(image is None for image in decoded):
        # An error from every file (a torchvision without nvjpeg) turns the GPU path off for these kinds.
        for item in encoded:
            _GPU_JPEG_MATCHES[(device.index, item.sampling)] = False
        logger.info("Decoding JPEG files on the CPU: the GPU decoder failed on every file of a batch.")
    images: list[torch.Tensor | None] = []
    for item, on_gpu in zip(encoded, decoded):
        key = (device.index, item.sampling)
        if on_gpu is None:
            images.append(_decode_on_cpu(item.data))
        elif key not in _GPU_JPEG_MATCHES:
            on_cpu = _decode_on_cpu(item.data)
            _GPU_JPEG_MATCHES[key] = on_cpu is not None and torch.equal(on_gpu.cpu(), on_cpu)
            if not _GPU_JPEG_MATCHES[key]:
                logger.info(
                    f"Decoding JPEG files with chroma subsampling {item.sampling} on the CPU: the GPU decoder "
                    "gave different pixels on this device."
                )
            images.append(on_gpu if _GPU_JPEG_MATCHES[key] else on_cpu)
        elif _GPU_JPEG_MATCHES[key]:
            images.append(on_gpu)
        else:
            images.append(_decode_on_cpu(item.data))
    return images


def _decode_local_image(path: str, gpu_device: torch.device | None = None) -> torch.Tensor | _EncodedJpeg | None:
    """Decode a local JPEG or PNG directly into RGB ``uint8`` CHW storage.

    Pillow remains the compatibility path for every other format and for files that torchvision
    cannot decode. Restricting the fast path to these two measured formats also avoids changing
    animated-image semantics: torchvision represents animated GIFs as a four-dimensional tensor,
    while Pillow exposes the first frame.

    This is separate from :func:`rfdetr.datasets.io_utils.decode_image`, which the dataset readers use:
    torchvision is a core dependency and yields the CHW tensor ``predict()`` consumes, whereas that
    function's ``simplejpeg`` fast path needs the ``[train]`` extra and returns HWC NumPy arrays.

    The file is read into memory once. Pillow validates the header of that in-memory buffer and
    torchvision decodes the same buffer, so a file changed on disk after the read cannot skip
    Pillow's decompression-bomb limit. The cost is that the whole encoded file is in memory before
    Pillow inspects its header, whereas opening the path with Pillow reads only the header; a file
    that ends up on the caller's Pillow path pays that read before Pillow opens it again.

    A file with an EXIF orientation is decoded here by Pillow from that same buffer and turned upright
    (:func:`rfdetr.utilities.exif.upright_image`), so it keeps the single read and the worker-thread
    decode. It is never left encoded for the GPU, which cannot apply the turn.

    Unlike Pillow, torchvision's bundled libjpeg and libpng print their messages about corrupt data
    (``Corrupt JPEG data: ...``) straight to the process's standard error. torchvision offers no hook to
    route them through ``logging``, and redirecting file descriptor 2 would affect the whole process,
    so they are left as is.

    With ``gpu_device``, a JPEG file whose header passes :func:`_decodes_on_gpu` is only read and checked here: the
    batch decodes it on that device with the rest of its JPEG files (:func:`_decode_jpegs_on_gpu`), which takes the
    CPU decode off the worker threads and the copy of the decoded pixels off the bus.

    Args:
        path: Local image path.
        gpu_device: The CUDA device the batch will decode suitable JPEG files on, or ``None`` to decode every file
            here.

    Returns:
        An RGB ``uint8`` CHW tensor, upright for a file with an EXIF orientation, the file's bytes as an
        :class:`_EncodedJpeg` for the GPU, or ``None`` when the caller should use Pillow.

    Raises:
        Image.DecompressionBombError: If Pillow's header check rejects an oversized image.
    """
    if not _IS_TORCHVISION_IMAGE_DECODE_AVAILABLE or Path(path).suffix.lower() not in {".jpeg", ".jpg", ".png"}:
        return None
    try:
        stream = io.BytesIO(Path(path).read_bytes())
        # Opening is lazy: Pillow validates the header (including its decompression-bomb limit),
        # while torchvision still owns the expensive pixel decode below.
        with Image.open(stream) as header:
            if header.format not in {"JPEG", "PNG"} or getattr(header, "n_frames", 1) != 1:
                return None
            # torchvision 0.21+ decodes a 16-bit PNG to uint16 (older releases raise), and either way the result is
            # rejected below, so read the bit depth first rather than pay for a full decode.
            if header.format == "PNG" and stream.getbuffer()[_PNG_BIT_DEPTH_OFFSET] == 16:
                return None
            # A photo with an EXIF orientation is decoded by Pillow from the bytes already read and turned upright as
            # training decodes it, here on the worker: nvjpeg cannot apply the tag, and Pillow stays the one
            # implementation of the turn. The steps match the caller's Pillow path: turn, convert, copy.
            orientation = exif_orientation(header)
            if orientation != 1:
                upright = upright_image(header, orientation)
                if upright.mode != "RGB":
                    upright = upright.convert("RGB")
                return _uint8_image_to_chw_view(np.array(upright, dtype=np.uint8, copy=True))
            on_gpu = gpu_device is not None and _decodes_on_gpu(header, gpu_device)
            sampling = JpegImagePlugin.get_sampling(header) if on_gpu else -1
    except OSError:
        # A missing or unreadable path and bytes Pillow cannot identify raise OSError. The caller then opens the path
        # with Pillow, which reports it with its usual error.
        return None
    # ``getbuffer()`` exposes the stream's own storage, so torchvision decodes exactly the bytes Pillow validated.
    # The view is also writable, which ``torch.frombuffer`` expects; it warns on a read-only ``bytes`` object.
    data = torch.frombuffer(stream.getbuffer(), dtype=torch.uint8)
    return _EncodedJpeg(data, sampling) if on_gpu else _decode_on_cpu(data)


def _uint8_chw_to_float(chw: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Widen a ``uint8`` CHW tensor to the default float dtype and scale it into ``[0, 1]``.

    Dtype and layout are converted together and the division is done in place on that fresh float
    allocation, so the pair costs one allocation rather than ``to_tensor``'s three.

    Args:
        chw: ``(C, H, W)`` ``uint8`` tensor, on any device.
        scale: 0-dim tensor holding ``255``, on ``chw``'s device and in the target dtype. It has to
            be a tensor rather than the Python ``int``: CUDA evaluates ``Tensor.div_(255)`` as a
            multiplication by ``255``'s reciprocal, which rounds differently from the host's
            division for just under half of all byte values (126 of 256, 1 ULP). A tensor divisor
            keeps IEEE-754 correctly rounded division on both, so the result does not depend on
            where it was computed.

    Returns:
        A contiguous ``(C, H, W)`` tensor in the current default floating-point dtype, scaled to
        ``[0, 1]``, byte-for-byte identical to ``to_tensor``'s output. For ``C == 1`` the leading
        dimension's own stride may differ from ``to_tensor``'s, which is immaterial: a size-1
        dimension's stride has no memory-layout effect.

    Examples:
        >>> chw = _uint8_image_to_chw_view(np.zeros((2, 2, 3), dtype=np.uint8))
        >>> _uint8_chw_to_float(chw, torch.tensor(255.0)).dtype
        torch.float32
    """
    widened = chw.to(dtype=torch.get_default_dtype(), memory_format=torch.contiguous_format)
    return widened.div_(scale)


@functools.lru_cache(maxsize=8)
def _uint8_scale(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return the ``255`` divisor :func:`_uint8_chw_to_float` takes, built once per device and dtype.

    Creating it on an accelerator is a blocking host-to-device copy (about 0.1 ms on MPS), paid on every batch before
    this cache. The tensor is only ever read.

    Args:
        device: Device the image tensors are on.
        dtype: Floating-point dtype they are widened to.

    Returns:
        A 0-dim tensor holding ``255``.

    Examples:
        >>> _uint8_scale(torch.device("cpu"), torch.float32)
        tensor(255.)
    """
    return torch.tensor(255, device=device, dtype=dtype)
