# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Apply ColorJitter defaults to RGB and non-RGB images.

Purpose: Keep omitted contrast independent per image on Kornia versions that share a batch mean. Scope: Adapt the
optional Kornia ColorJitter backend for non-RGB batches. Usage: Construct through the ColorJitter factory with flags for
omitted factors. Outputs: Return the batch with each selected image adjusted in the sampled order. Failure: Kornia
rejects invalid ranges and unsupported non-neutral RGB-only adjustments. Used by: The ColorJitter factory in
rfdetr.datasets.kornia_transforms.
"""

from math import tau
from typing import Any, cast

import torch
from kornia.augmentation import ColorJitter
from kornia.enhance import (
    adjust_brightness_accumulative,
    adjust_contrast_with_mean_subtraction,
    adjust_hue,
    adjust_saturation_with_gray_subtraction,
)
from torch import Tensor

# The sampled order indexes the four operations in Kornia's ColorJitter parameter generator.
_FACTOR_NAMES = ("brightness", "contrast", "saturation", "hue")
_ADJUSTMENTS = (
    adjust_brightness_accumulative,
    adjust_contrast_with_mean_subtraction,
    adjust_saturation_with_gray_subtraction,
    adjust_hue,
)


class ColorJitterWithDefaults(ColorJitter):  # type: ignore[misc]
    """Apply the configured factor defaults to the supported image channels."""

    def __init__(self, rgb_defaults: tuple[str, ...], default_contrast: bool, **kwargs: Any) -> None:
        """Remember which factors came from the defaults."""
        super().__init__(**kwargs)
        self.rgb_defaults = rgb_defaults
        self.default_contrast = default_contrast

    def apply_transform(
        self, input: Tensor, params: dict[str, Tensor], flags: dict[str, Any], transform: Tensor | None = None
    ) -> Tensor:
        """Use an image-local contrast mean and skip neutral RGB-only operations for non-RGB inputs."""
        if input.shape[1] == 3:
            return cast(Tensor, super().apply_transform(input, params, flags, transform))

        output = input
        # Older Kornia versions call RGB-only operations even at their neutral factors.
        for operation in params["order"].tolist():
            name = _FACTOR_NAMES[operation]
            if name in self.rgb_defaults:
                continue
            factor = params[f"{name}_factor"]
            neutral = 0.0 if name == "hue" else 1.0
            if not (factor != neutral).any():
                continue

            if name == "contrast" and self.default_contrast:
                # A non-RGB contrast default must not use another image's pixels to center this one.
                mean = output.mean(dim=(-3, -2, -1), keepdim=True)
                output = torch.lerp(mean, output, factor.to(output).reshape(-1, 1, 1, 1)).clamp(0, 1)
            else:
                output = _ADJUSTMENTS[operation](output, factor * tau if name == "hue" else factor)
        return output
