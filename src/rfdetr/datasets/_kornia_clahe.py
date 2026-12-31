# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Equalize the lightness of each image with a clip limit sampled for it.

Purpose: Apply CLAHE as Albumentations does. Kornia's RandomClahe equalizes red, green and blue separately, which shifts
colors, and uses the clip limit of the first image for the whole batch. Scope: Equalize images for the optional Kornia
backend. Usage: Construct through the CLAHE factory. Outputs: Return a batch of the same shape. Failure: Kornia rejects
an invalid clip limit range or grid size. Used by: The CLAHE factory in rfdetr.datasets.kornia_transforms.
"""

from typing import Any, cast

import kornia.augmentation as kornia_augmentation
import torch
from kornia.color import lab_to_rgb, rgb_to_lab
from kornia.enhance import equalize_clahe
from torch import Tensor

#: Upper bound of the lightness channel of Kornia's Lab images.
_MAX_LIGHTNESS = 100.0

#: Some supported Kornia releases leave ``RandomClahe`` out of ``__all__``, so mypy does not see it as exported.
RandomClahe: Any = cast(Any, kornia_augmentation).RandomClahe


class RandomLightnessClahe(RandomClahe):  # type: ignore[misc]
    """Equalize the Lab lightness of RGB images, and each channel of images with another channel count."""

    def apply_transform(
        self, input: Tensor, params: dict[str, Tensor], flags: dict[str, Any], transform: Tensor | None = None
    ) -> Tensor:
        """Equalize each selected image with its own clip limit."""
        # Earlier noise can leave values outside [0, 1], which would turn into wrong Lab colors.
        images = input.clamp(0, 1)
        is_rgb = images.shape[1] == 3
        lab = rgb_to_lab(images) if is_rgb else None
        # Kornia truncates to 256 levels. Round first, as OpenCV does when Albumentations converts an image to Lab.
        planes = images if lab is None else (lab[:, :1] / _MAX_LIGHTNESS * 255).round().clamp(0, 255) / 255
        # ``equalize_clahe`` takes a single clip limit, so the images go through it one at a time.
        equalized = torch.cat(
            [
                equalize_clahe(plane[None], clip_limit, flags["grid_size"], flags["slow_and_differentiable"])
                for plane, clip_limit in zip(planes, params["clip_limit_factor"].tolist(), strict=True)
            ]
        )
        if lab is None:
            return equalized
        rgb: Tensor = lab_to_rgb(torch.cat([equalized * _MAX_LIGHTNESS, lab[:, 1:]], dim=1))
        return rgb
