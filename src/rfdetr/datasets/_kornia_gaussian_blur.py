# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Apply Kornia Gaussian blur with a kernel size derived from each sampled sigma.

Purpose:
    Implement the Albumentations 2.x automatic kernel convention for shared augmentation settings on Kornia.
Scope:
    Handle sigma-based support and image borders while preserving Kornia's batch sampling, probability, and replay.
Usage:
    The GaussianBlur factory imports this module lazily when a configuration supplies sigma limits and requests an
    automatic kernel. The augmentation pipeline owns the transform instance and invokes it on selected image rows.
Outputs:
    Return an image tensor of the same shape. One-tap draws preserve the input pixels exactly.
Failure:
    Kornia validates the sigma range. Repeated reflection handles source images too small for native reflection padding.
Used by:
    The post-resize Kornia pipeline and the native-size training prefix that runs before geometric resizing.
"""

import math
from typing import Any

import torch
from kornia.augmentation import RandomGaussianBlur
from kornia.filters import filter2d_separable, get_gaussian_kernel1d
from torch import Tensor


def _reflected_indices(size: int, radius: int, device: torch.device) -> Tensor:
    """Return reflect-padding indices even when the padding exceeds the axis length."""
    if size == 1:
        return torch.zeros(size + 2 * radius, dtype=torch.long, device=device)
    span = size - 1
    positions = torch.arange(-radius, size + radius, device=device).remainder(2 * span)
    return span - (positions - span).abs()


class _RandomGaussianBlurBySigma(RandomGaussianBlur):  # type: ignore[misc]
    """Use Albumentations 2.x Gaussian kernel support while keeping Kornia's augmentation protocol."""

    def __init__(self, sigma: tuple[float, float], *, p: float) -> None:
        """Set the shared sigma range and a fixed convolution width for batched filtering."""
        # Round the bound up so rounding the sampled sigma in float32 cannot grow past the allocated kernel.
        radius = math.ceil(sigma[1] * 3.5)
        kernel_size = 2 * radius + 1
        super().__init__(kernel_size=(kernel_size, kernel_size), sigma=sigma, p=p)
        self._radius = radius

    def apply_transform(
        self,
        input: Tensor,
        params: dict[str, Tensor],
        flags: dict[str, Any],
        transform: Tensor | None = None,
    ) -> Tensor:
        """Mask each Gaussian kernel to its sampled radius and preserve one-tap identity rows."""
        radius = self._radius
        if radius == 0:
            return input

        # Match the double-precision support cutoff regardless of the image dtype. Kornia samples on CPU by default.
        sampled_sigma = params["sigma"]
        support_sigma = sampled_sigma.cpu() if sampled_sigma.device.type == "mps" else sampled_sigma
        sample_radius = (
            (support_sigma.to(torch.float64) * 3.5).floor().to(device=input.device, dtype=torch.long)[:, None]
        )
        dtype = torch.float64 if input.dtype == torch.float64 else torch.float32
        sigma = sampled_sigma.to(device=input.device, dtype=dtype)
        # A one-tap kernel is identity. Use a valid sigma to construct its masked coefficients when sigma is zero.
        blur = sample_radius > 0
        safe_sigma = torch.where(blur, sigma[:, None], 1.0)
        offsets = torch.arange(-radius, radius + 1, device=input.device)
        kernel = get_gaussian_kernel1d(offsets.numel(), safe_sigma).masked_fill(offsets.abs() > sample_radius, 0)

        height, width = input.shape[-2:]
        if radius < min(height, width):
            filtered = filter2d_separable(input, kernel, kernel, normalized=True)
        else:
            # PyTorch's native reflection pad requires each pad to be shorter than its axis. OpenCV repeats
            # reflection when a kernel extends farther, so fold the indices before using a valid convolution.
            rows = _reflected_indices(height, radius, input.device)
            columns = _reflected_indices(width, radius, input.device)
            padded = input.index_select(-2, rows).index_select(-1, columns)
            filtered = filter2d_separable(padded, kernel, kernel, normalized=True, padding="valid")
        return torch.where(blur[:, :, None, None], filtered, input)
