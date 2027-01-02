# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Kornia perspective warp that samples its corners like Albumentations."""

from typing import cast

import torch
from kornia.augmentation import RandomPerspective
from torch import Tensor

#: Albumentations wraps every corner offset at this fraction of the image side, so opposite corners never cross.
_MAX_CORNER_OFFSET: float = 0.32


class RandomPerspectiveByScale(RandomPerspective):  # type: ignore[misc]
    """Stretch a randomly distorted inner quadrilateral over the frame, as Albumentations ``Perspective`` does.

    Kornia's own sampling moves the image corners inwards instead, which shrinks the content and leaves black borders.
    """

    def __init__(self, scale: tuple[float, float], *, p: float) -> None:
        """Keep the range of the corner offsets' standard deviation, as a fraction of the image side."""
        super().__init__(p=p)
        self.scale = scale

    def generate_parameters(self, batch_shape: tuple[int, ...]) -> dict[str, Tensor]:
        """Sample the inner corners of each image and where they end up."""
        params = cast(dict[str, Tensor], super().generate_parameters(batch_shape))
        corners = params["start_points"]
        std = corners.new_empty(corners.shape[0], 1, 1).uniform_(*self.scale)
        offsets = (torch.randn_like(corners) * std).abs() % _MAX_CORNER_OFFSET
        # Corner coordinates are 0 or the last pixel, so this moves each one towards the opposite side.
        last_pixel = corners.amax(dim=1, keepdim=True)
        inner_corners = corners + offsets * (last_pixel - 2 * corners)
        # With keep_size, Albumentations also enlarges the result by image side / longest inner side.
        top, right, bottom, left = (inner_corners - inner_corners.roll(-1, dims=1)).norm(dim=-1).unbind(dim=1)
        inner_size = torch.stack((torch.maximum(top, bottom), torch.maximum(left, right)), dim=-1).unsqueeze(1)
        params["start_points"] = inner_corners
        params["end_points"] = corners * last_pixel / inner_size
        return params
