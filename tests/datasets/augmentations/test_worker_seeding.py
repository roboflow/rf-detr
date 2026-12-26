# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Every DataLoader worker draws its own Albumentations parameters."""

import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from rfdetr.datasets.transforms import AlbumentationsWrapper
from rfdetr.training.module_data import _worker_init_fn
from tests._markers import _requires_albumentations

_WORKERS = 2
_SAMPLES = 8
_ROTATE = {"Rotate": {"limit": 45, "p": 1.0}}
_NESTED_ROTATE = {"OneOf": {"transforms": [_ROTATE], "p": 1.0}}
#: Workers copy the parent's state either way. ``fork`` starts much faster, but crashes on macOS once the test process
#: has started threads, so only Linux uses it.
_START_METHOD = "fork" if sys.platform == "linux" else "spawn"


def _augmented_box(wrapper: AlbumentationsWrapper) -> torch.Tensor:
    """Return an off-center box after one call of *wrapper*, which reveals the parameters the call drew.

    Examples:
        >>> _augmented_box(lambda image, target: (image, target)).tolist()
        [10.0, 20.0, 30.0, 36.0]
    """
    target = {"boxes": torch.tensor([[10.0, 20.0, 30.0, 36.0]]), "labels": torch.tensor([1])}
    return wrapper(Image.new("RGB", (64, 64)), target)[1]["boxes"][0]


class _DrawnBoxes(Dataset):
    """Return the box each wrapper produces from the same input, so equal rows mean equal random draws.

    Defined at module scope so a spawned worker can import it.

    Examples:
        >>> boxes = _DrawnBoxes([lambda image, target: (image, target)])
        >>> len(boxes), tuple(boxes[0].shape)
        (8, (1, 4))
    """

    def __init__(self, wrappers: list[AlbumentationsWrapper]) -> None:
        """Keep the wrappers that the workers apply.

        Args:
            wrappers: Transforms applied independently to every sample.
        """
        self.wrappers = wrappers

    def __len__(self) -> int:
        """Return the fixed number of samples."""
        return _SAMPLES

    def __getitem__(self, index: int) -> torch.Tensor:
        """Return one augmented box per wrapper."""
        return torch.stack([_augmented_box(wrapper) for wrapper in self.wrappers])


def _epochs(seed: int, count: int) -> list[torch.Tensor]:
    """Return ``[sample, wrapper, 4]`` boxes for *count* epochs of a loader that restarts its workers every epoch.

    Examples:
        >>> _epochs(seed=0, count=1)[0].shape  # doctest: +SKIP
        torch.Size([8, 3, 4])

    The doctest is skipped because it starts worker processes.
    """
    dataset = _DrawnBoxes(AlbumentationsWrapper.from_config([_ROTATE, _ROTATE, _NESTED_ROTATE]))
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=None,
        num_workers=_WORKERS,
        worker_init_fn=_worker_init_fn,
        multiprocessing_context=_START_METHOD,
        generator=torch.Generator().manual_seed(seed),
    )
    return [torch.stack(list(loader)) for _ in range(count)]


@_requires_albumentations
class TestAlbumentationsWorkerSeeding:
    """Albumentations keeps its own random state, which workers copy unless the wrapper reseeds it."""

    @pytest.fixture(scope="class")
    def drawn_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Two epochs of one loader, then the first epoch of a second loader built with the same seed."""
        first, second = _epochs(seed=7, count=2)
        (repeated,) = _epochs(seed=7, count=1)
        return first, second, repeated

    @pytest.mark.parametrize("wrapper_index", [pytest.param(0, id="rotate"), pytest.param(2, id="nested_rotate")])
    def test_workers_draw_different_parameters(
        self, drawn_boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor], wrapper_index: int
    ) -> None:
        """No two samples of an epoch share a rotation, whichever worker loaded them."""
        first, _, _ = drawn_boxes
        assert len(torch.unique(first[:, wrapper_index], dim=0)) == _SAMPLES

    def test_equal_wrappers_draw_different_parameters(
        self, drawn_boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        """Two equal transforms in one pipeline do not repeat each other's rotation."""
        first, _, _ = drawn_boxes
        assert not (first[:, 0] == first[:, 1]).all(dim=1).any()

    def test_restarted_workers_do_not_repeat_epoch(
        self, drawn_boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        """Workers that restart for the second epoch draw new parameters."""
        first, second, _ = drawn_boxes
        assert not (first == second).all(dim=2).any()

    def test_same_loader_seed_repeats_draws(self, drawn_boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
        """A second loader with the same seed reproduces the augmentations exactly."""
        first, _, repeated = drawn_boxes
        assert torch.equal(first, repeated)

    @patch("rfdetr.datasets.transforms.get_worker_info", return_value=SimpleNamespace(seed=11))
    def test_flips_in_one_container_are_independent(self, _worker_info: Any) -> None:
        """Horizontal and vertical flips inside one container also fire alone, not only together."""
        flips = [{"HorizontalFlip": {"p": 0.5}}, {"VerticalFlip": {"p": 0.5}}]
        (wrapper,) = AlbumentationsWrapper.from_config([{"Sequential": {"transforms": flips, "p": 1.0}}])

        corners = {tuple(_augmented_box(wrapper)[:2].tolist()) for _ in range(100)}

        assert corners == {(10.0, 20.0), (34.0, 20.0), (10.0, 28.0), (34.0, 28.0)}

    def test_main_process_keeps_explicit_seed(self) -> None:
        """Outside a worker, a seed set on the Albumentations transform still decides the draws."""
        wrappers = AlbumentationsWrapper.from_config([_ROTATE, _ROTATE])
        for wrapper in wrappers:
            wrapper.transform.set_random_seed(3)

        first, second = (_augmented_box(wrapper) for wrapper in wrappers)

        assert torch.equal(first, second)
