# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Image preprocessing shared by the export inference helpers.

Every exported format consumes the same tensor: ImageNet-normalised float32 at the model's spatial resolution, resized
with :meth:`rfdetr.detr.RFDETR.predict`'s default convention (``antialias=False``). Only the memory layout differs --
ONNX, OpenVINO and ExecuTorch take NCHW, while TFLite takes NHWC because ``onnx2tf`` transposes at export time. That
transpose is the caller's job; this module produces NCHW.
"""

from __future__ import annotations

import contextlib
import os

import numpy as np
from numpy.typing import NDArray
from PIL import Image as PILImage

from rfdetr.datasets._pillow_worker import CHANNEL_MODES, convert_image, to_8bit_grayscale
from rfdetr.export._resize import _bilinear_resize_half_pixel
from rfdetr.utilities.exif import exif_orientation, upright_image

IMAGENET_MEAN: list[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: list[float] = [0.229, 0.224, 0.225]


def load_upright_rgb(path: str | os.PathLike[str]) -> PILImage.Image:
    """Load an image file as RGB pixels for a three-channel model.

    The image is turned upright for its EXIF orientation, and 16-bit grayscale pixels are scaled to 8 bits with
    :func:`~rfdetr.datasets._pillow_worker.to_8bit_grayscale` before the RGB conversion, which on its own clips every
    value above 255 to white.

    Args:
        path: Image file to load.

    Returns:
        The decoded RGB image, closed from its file.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = os.path.join(tmp, "gray16.png")
        ...     PILImage.fromarray(np.full((2, 4), 32768, dtype=np.uint16)).save(path)
        ...     load_upright_rgb(path).getpixel((0, 0))
        (127, 127, 127)
    """
    with PILImage.open(path) as image:
        upright = upright_image(image, exif_orientation(image))
        return to_8bit_grayscale(upright).convert("RGB")


def preprocess_to_nchw(
    image: PILImage.Image,
    height: int,
    width: int,
    channels: int = 3,
) -> NDArray[np.float32]:
    """Resize and normalise a PIL image to a ``(1, C, H, W)`` float32 NCHW tensor.

    Resizes with ``RFDETR.predict()``'s default convention -- bilinear, half-pixel centers,
    ``antialias=False`` -- via ``torchvision`` when importable or the pure-NumPy
    :func:`~rfdetr.export._resize._bilinear_resize_half_pixel` otherwise (float32 op-order noise only). PIL resize is
    not used: both its BILINEAR and BICUBIC filters apply adaptive antialiasing when downscaling and diverge from
    predict(), shifting confidence scores. ImageNet statistics cycle across channels as in prediction, so the
    fourth channel uses the red channel's mean and standard deviation.

    Args:
        image: Input PIL image. Four-channel models require stored alpha, as in ``predict()``.
        height: Target spatial height expected by the model.
        width: Target spatial width expected by the model.
        channels: Number of channels the model expects (1 for grayscale, 3 for RGB, 4 for RGBA).

    Returns:
        Float32 ndarray of shape ``(1, channels, height, width)``.

    Raises:
        ValueError: If the image cannot supply the requested channels.

    Examples:
        >>> from PIL import Image
        >>> preprocess_to_nchw(Image.new("RGB", (8, 8)), height=4, width=4).shape
        (1, 3, 4, 4)
    """
    pil_mode = CHANNEL_MODES.get(channels)
    if pil_mode is None:
        raise ValueError(
            f"Image with {len(image.getbands())} channels cannot supply num_channels={channels}. "
            "Use a preprocessed array for channel counts other than 1, 3 or 4."
        )
    if pil_mode == "RGBA":
        # Some Pillow decoders only reveal the stored bands when the pixels load.
        image.load()
        pil_img = convert_image(image, pil_mode, f"Image with {len(image.getbands())} channels")
    else:
        pil_img = to_8bit_grayscale(image).convert(pil_mode)
    mean_list = [IMAGENET_MEAN[i % 3] for i in range(channels)]
    std_list = [IMAGENET_STD[i % 3] for i in range(channels)]

    with contextlib.suppress(ImportError):
        # Match predict()'s default convention: torchvision to_tensor -> resize(antialias=False) -> normalize.
        # antialias=False mirrors predict()'s default (``antialias=False``); torchvision's float-tensor default is True.
        import torch
        import torchvision.transforms.functional as _F  # noqa: N812

        with torch.no_grad():
            t = _F.to_tensor(pil_img)
            t = _F.resize(t, [height, width], antialias=False)
            t = _F.normalize(t, mean_list, std_list)
        return np.asarray(t.unsqueeze(0).cpu().numpy(), dtype=np.float32)

    # Torch-free fallback: same antialias-free half-pixel bilinear as predict()'s default, in NumPy.
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    if arr.ndim == 2:  # "L" -> (H, W); needs (H, W, 1)
        arr = arr[:, :, np.newaxis]
    chw = _bilinear_resize_half_pixel(arr.transpose(2, 0, 1), height, width)
    mean = np.array(mean_list, dtype=np.float32)[:, np.newaxis, np.newaxis]
    std = np.array(std_list, dtype=np.float32)[:, np.newaxis, np.newaxis]
    chw = (chw - mean) / std
    return np.expand_dims(chw, axis=0).astype(np.float32)  # (1, C, H, W)
