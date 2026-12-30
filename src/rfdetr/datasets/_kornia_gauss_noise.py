# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Add Gaussian noise with a mean and standard deviation sampled for each image.

Purpose: Apply the ranges of Albumentations' GaussNoise, which Kornia's RandomGaussianNoise reduces to single values.
Scope: Sample the noise for the optional Kornia backend. Usage: Construct through the GaussNoise factory. Outputs:
Return the batch with noise added to the selected images, without clipping. Failure: PyTorch rejects a range whose
bounds are in the wrong order. Used by: The GaussNoise factory in rfdetr.datasets.kornia_transforms.
"""

from typing import Any

import torch
from kornia.augmentation import RandomGaussianNoise
from torch import Tensor


class RandomGaussianNoiseByRange(RandomGaussianNoise):  # type: ignore[misc]
    """Sample the mean and standard deviation of the noise for each image."""

    def __init__(
        self, std_range: tuple[float, float], mean_range: tuple[float, float], *, per_channel: bool, p: float
    ) -> None:
        """Keep the ranges and whether each channel gets its own noise."""
        super().__init__(p=p)
        self.std_range = std_range
        self.mean_range = mean_range
        self.per_channel = per_channel

    def generate_parameters(self, batch_shape: tuple[int, ...]) -> dict[str, Tensor]:
        """Sample the strength and the shift of the noise for each image."""
        return {
            "std": torch.empty(batch_shape[0], device=self.device, dtype=self.dtype).uniform_(*self.std_range),
            "mean": torch.empty(batch_shape[0], device=self.device, dtype=self.dtype).uniform_(*self.mean_range),
        }

    def forward(self, input: Tensor, params: dict[str, Tensor] | None = None, **kwargs: Any) -> Tensor:
        """Retain the pixel draw when Kornia replays the pipeline's parameters."""
        output: Tensor = super().forward(input, params=params, **kwargs)
        # Kornia can copy the incoming parameters before applying the transform. Save the draw
        # on the original dictionary as well so AugmentationSequential keeps it for replay.
        if params is not None and "unit_noise" not in params and "unit_noise" in self._params:
            params["unit_noise"] = self._params["unit_noise"]
        return output

    def apply_transform(
        self, input: Tensor, params: dict[str, Tensor], flags: dict[str, Any], transform: Tensor | None = None
    ) -> Tensor:
        """Add the noise to the images."""
        noise = params.get("unit_noise")
        if noise is None:
            noise = torch.randn_like(input if self.per_channel else input[:, :1])
            # Keep the draw, so that replaying the parameters gives the same images.
            self._params["unit_noise"] = noise
        else:
            # A non-blocking copy to the CPU returns before the values arrive, and the sum below would read them.
            noise = noise.to(input)
        std, mean = (params[name].to(input).reshape(-1, 1, 1, 1) for name in ("std", "mean"))
        return input + noise * std + mean
