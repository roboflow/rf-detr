# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""RF-DETR's own Albumentations transforms survive the hand-over to spawned DataLoader workers."""

import pickle
from collections.abc import Callable
from typing import Any

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from rfdetr.datasets import transforms
from rfdetr.datasets.aug_configs import AUG_CONFIG
from rfdetr.datasets.coco import make_coco_transforms, make_coco_transforms_square_div_64
from tests._markers import _requires_albumentations


class _TransformedSamples(Dataset):
    """Apply one training pipeline per index to a fixed 200x120 image with one box.

    Defined at module scope so a spawned worker can import it, as it imports RF-DETR's dataset classes.

    Examples:
        >>> samples = _TransformedSamples([lambda image, target: (torch.zeros(3, 4, 4), target)])
        >>> len(samples), tuple(samples[0].shape)
        (1, (3, 4, 4))
    """

    def __init__(self, pipelines: list[Callable[..., Any]]) -> None:
        """Keep the pipelines that the worker applies.

        Args:
            pipelines: Image and target transforms, one per index.
        """
        self.pipelines = pipelines

    def __len__(self) -> int:
        """Return the number of pipelines."""
        return len(self.pipelines)

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return the image tensor that pipeline ``index`` makes of the sample image."""
        target = {
            "boxes": torch.tensor([[20.0, 30.0, 80.0, 90.0]]),
            "labels": torch.tensor([1]),
            "size": torch.tensor([120, 200]),
            "orig_size": torch.tensor([120, 200]),
        }
        image, _ = self.pipelines[index](Image.new("RGB", (200, 120)), target)
        return image


@_requires_albumentations
class TestCustomTransformPickling:
    """Transforms RF-DETR builds on top of Albumentations pickle by reference to their module."""

    @pytest.mark.parametrize(
        ("name", "params"),
        [
            pytest.param("CappedLongestMaxSize", {"max_size": 64}, id="CappedLongestMaxSize"),
            pytest.param(
                "AspectRandomSizedCrop",
                {"min_max_height": (8, 16), "size": (16, 32)},
                id="AspectRandomSizedCrop",
            ),
        ],
    )
    def test_pickle_round_trip_keeps_class(self, name: str, params: dict[str, Any]) -> None:
        """A built transform unpickles to an instance of the same class, found by its module-level name."""
        transform = transforms._build_albu_transform(name, params)

        restored = pickle.loads(pickle.dumps(transform))

        assert type(restored) is type(transform)
        assert getattr(transforms, name) is type(transform)

    def test_unknown_module_attribute_raises_attribute_error(self) -> None:
        """A name that is no RF-DETR transform class stays a missing module attribute."""
        with pytest.raises(AttributeError, match="NotATransform"):
            transforms.NotATransform

    def test_spawned_worker_runs_training_pipelines(self) -> None:
        """A spawn-started worker receives and runs the non-square and aspect-preserving training pipelines."""
        pipelines = [
            make_coco_transforms_square_div_64("train", (384, 672), aug_config=AUG_CONFIG),
            make_coco_transforms("train", 560, aug_config=AUG_CONFIG),
        ]
        loader = DataLoader(
            _TransformedSamples(pipelines), batch_size=None, num_workers=1, multiprocessing_context="spawn"
        )

        images = list(loader)

        assert [image.shape[0] for image in images] == [3, 3]
