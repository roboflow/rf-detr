# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for DatasetGridSaver — verifies that annotated grid images are written without OpenCV layout errors across all
supported OpenCV versions."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from rfdetr.datasets import save_grids
from rfdetr.datasets.save_grids import DatasetGridSaver


@pytest.mark.parametrize("channels", [1, 3, 4])
def test_uint8_transfer_dataset_grid_keeps_original_pixels(channels: int) -> None:
    """Preview raw loader images before device normalization, including grayscale and RGBA."""
    image = torch.arange(channels * 12, dtype=torch.uint8).reshape(channels, 3, 4)
    expected = image[:3] if channels >= 3 else image.expand(3, -1, -1)
    np.testing.assert_array_equal(save_grids.denormalize_for_display(image), expected.permute(1, 2, 0).numpy())


class _FakeDataset:
    """Minimal dataset returning a single synthetic image + target."""

    def __init__(self, num_samples: int = 4, include_masks: bool = False) -> None:
        self.num_samples = num_samples
        self.include_masks = include_masks

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx):
        # CHW float tensor in ImageNet-normalised range
        image = torch.zeros(3, 224, 224)
        target = {
            "size": torch.tensor([224, 224]),
            "boxes": torch.tensor([[0.25, 0.25, 0.5, 0.5], [0.6, 0.6, 0.2, 0.2]]),
            "labels": torch.tensor([0, 1]),
        }
        if self.include_masks:
            masks = torch.zeros((2, 224, 224), dtype=torch.bool)
            masks[0, 48:112, 48:112] = True
            masks[1, 120:168, 120:168] = True
            target["masks"] = masks
        return image, target


def _collate(batch):
    """Collate ``(image, target)`` pairs into the NestedTensor batch format.

    Example:
        >>> batch = [(
        ...     torch.zeros(3, 4, 4),
        ...     {"boxes": torch.zeros((0, 4)),
        ...      "labels": torch.zeros(0, dtype=torch.long),
        ...      "size": torch.tensor([4, 4])}
        ... )]
        >>> nested, targets = _collate(batch)
        >>> len(targets), tuple(nested.tensors.shape)
        (1, (1, 3, 4, 4))
    """
    from rfdetr.utilities import nested_tensor_from_tensor_list

    images, targets = zip(*batch)
    # NestedTensor expected by DatasetGridSaver
    nested = nested_tensor_from_tensor_list(list(images))
    return nested, list(targets)


def test_save_grid_writes_files(tmp_path: Path) -> None:
    """DatasetGridSaver must write JPEG grid files without raising OpenCV errors."""
    dataset = _FakeDataset(num_samples=4)
    loader = DataLoader(dataset, batch_size=2, collate_fn=_collate)

    saver = DatasetGridSaver(loader, tmp_path, max_batches=2, dataset_type="train")
    saver.save_grid()

    grids = list(tmp_path.glob("train_batch*_grid.jpg"))
    assert len(grids) == 2, f"Expected 2 grid files, got {len(grids)}"
    for grid_path in grids:
        with Image.open(grid_path) as pil_img:
            img = np.array(pil_img)
        assert img.ndim == 3
        assert img.shape[2] == 3


@pytest.fixture
def annotated_masks(mocker) -> list:
    """Replace ``MaskAnnotator`` with a recorder and return the list of per-call instance masks."""
    captured_masks = []

    class _FakeMaskAnnotator:
        def __init__(self, opacity: float) -> None:
            self.opacity = opacity

        def annotate(self, scene, detections):
            captured_masks.append(None if detections.mask is None else detections.mask.copy())
            return scene

    mocker.patch.object(save_grids, "MaskAnnotator", _FakeMaskAnnotator)
    return captured_masks


def test_save_grid_passes_masks_to_supervision(tmp_path: Path, annotated_masks: list) -> None:
    """Segmentation targets should be forwarded to supervision as instance masks."""
    loader = DataLoader(_FakeDataset(num_samples=1, include_masks=True), batch_size=1, collate_fn=_collate)

    DatasetGridSaver(loader, tmp_path, max_batches=1, dataset_type="train").save_grid()

    assert len(annotated_masks) == 1
    assert annotated_masks[0].shape == (2, 224, 224)
    assert annotated_masks[0].dtype == bool
    assert annotated_masks[0][0, 48:112, 48:112].all()


def test_save_grid_skips_mask_annotator_without_masks(tmp_path: Path, annotated_masks: list) -> None:
    """Targets without a 'masks' entry must not trigger mask_annotator.annotate."""
    loader = DataLoader(_FakeDataset(num_samples=1, include_masks=False), batch_size=1, collate_fn=_collate)

    DatasetGridSaver(loader, tmp_path, max_batches=1, dataset_type="train").save_grid()

    assert annotated_masks == []


class TestExtractMasks:
    """Unit tests for DatasetGridSaver._extract_masks guard clauses and shape realignment."""

    @pytest.mark.parametrize(
        ("masks", "num_instances"),
        [
            pytest.param(torch.zeros((1, 2, 4, 4), dtype=torch.bool), 2, id="ndim_4_not_3"),
            pytest.param(torch.zeros((1, 4, 4), dtype=torch.bool), 2, id="fewer_masks_than_instances"),
        ],
    )
    @patch.object(save_grids.logger, "warning", side_effect=lambda msg, *args: msg % args)
    def test_returns_none_and_logs_warning_on_invalid_input(
        self,
        warning: MagicMock,
        masks,
        num_instances,
    ) -> None:
        """Malformed or insufficient masks fall back to None with a logged warning."""
        result = DatasetGridSaver._extract_masks({"masks": masks}, image_shape=(4, 4), num_instances=num_instances)

        assert result is None
        warning.assert_called_once()

    def test_returns_none_silently_on_0d_masks(self) -> None:
        """A 0-d masks tensor is rejected before the len() call that would otherwise raise TypeError."""
        target = {"masks": torch.tensor(0.0)}

        result = DatasetGridSaver._extract_masks(target, image_shape=(4, 4), num_instances=1)

        assert result is None

    @pytest.mark.parametrize(
        ("mask_shape", "image_shape"),
        [
            pytest.param((8, 8), (4, 4), id="crop_larger_source"),
            pytest.param((4, 4), (8, 8), id="pad_smaller_source"),
        ],
    )
    def test_realigns_mismatched_spatial_shape(self, mask_shape, image_shape) -> None:
        """Masks at a different spatial resolution than the rendered image are cropped/padded to align."""
        masks = torch.zeros((1, *mask_shape), dtype=torch.bool)
        masks[0, :4, :4] = True
        target = {"masks": masks}

        result = DatasetGridSaver._extract_masks(target, image_shape=image_shape, num_instances=1)

        assert result.shape == (1, *image_shape)
        assert result.dtype == bool
        assert result[0, :4, :4].all()
