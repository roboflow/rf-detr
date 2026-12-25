# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Kornia ColorJitter whose default saturation and hue apply to three-channel images only."""

from typing import Any, cast

import torch
from kornia.augmentation import ColorJitter
from torch import Tensor

#: The factor at which Kornia skips the adjustment, whatever the channel count.
_NEUTRAL_FACTORS = {"saturation": 1.0, "hue": 0.0}


class RgbDefaultsColorJitter(ColorJitter):  # type: ignore[misc]
    """Switch off the saturation and hue factors the config left out when the images are not RGB."""

    def __init__(self, rgb_defaults: tuple[str, ...], **kwargs: Any) -> None:
        """Remember which of ``"saturation"`` and ``"hue"`` hold a default range instead of a configured one."""
        super().__init__(**kwargs)
        self.rgb_defaults = rgb_defaults

    def generate_parameters(self, batch_shape: tuple[int, ...]) -> dict[str, Tensor]:
        """Sample every factor, then neutralize the default RGB-only ones for other channel counts."""
        params = cast(dict[str, Tensor], super().generate_parameters(batch_shape))
        if batch_shape[1] != 3:
            for name in self.rgb_defaults:
                params[f"{name}_factor"] = torch.full_like(params[f"{name}_factor"], _NEUTRAL_FACTORS[name])
        return params
