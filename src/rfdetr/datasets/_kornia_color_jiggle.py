# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Extend Kornia's brightness sampling to cover wider training augmentation ranges.

Purpose: Preserve the distribution of brightness deltas that extend beyond the bounds accepted by ColorJiggle.
Scope: Adapt brightness sampling for the optional Kornia backend. Inherit probability, contrast, operation order,
    and pixel clipping from Kornia.
Usage: Construct the transform with an ordered brightness factor pair when the standard ColorJiggle cannot sample it.
Outputs: Return the existing ColorJiggle parameters with one brightness factor per selected image.
Failure: Invalid config values are rejected by the factory or by the inherited Kornia constructor. Importing the
    module requires the optional Kornia package.
Used by: The RandomBrightnessContrast factory in rfdetr.datasets.kornia_transforms.
"""

from typing import Any, cast

from kornia.augmentation import ColorJiggle
from torch import Tensor


class WideBrightnessColorJiggle(ColorJiggle):  # type: ignore[misc]
    """Sample a wide brightness range and let Kornia apply it to the input pixels."""

    def __init__(self, brightness: tuple[float, float], *, contrast: Any, p: float) -> None:
        """Use Kornia's unit-width brightness draw as the basis for the requested range."""
        super().__init__(brightness=(1.0, 2.0), contrast=contrast, p=p)
        self.brightness_bounds = brightness

    def generate_parameters(self, batch_shape: tuple[int, ...]) -> dict[str, Tensor]:
        """Rescale each uniform draw to the brightness factor range."""
        params = cast(dict[str, Tensor], super().generate_parameters(batch_shape))
        unit_draw = params["brightness_factor"] - 1.0
        low, high = self.brightness_bounds
        # Kornia clips the adjusted pixels. Clipping the factor first would change the result after noise.
        params["brightness_factor"] = low * (1.0 - unit_draw) + high * unit_draw
        return params
