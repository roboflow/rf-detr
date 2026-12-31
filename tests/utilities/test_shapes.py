# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the ``(height, width)`` size helper."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from rfdetr import Resolution
from rfdetr.utilities.shapes import as_pair


class TestResolution:
    """Named sides must be positive integers supplied by keyword."""

    def test_requires_keywords(self) -> None:
        """Positional arguments cannot silently swap height and width."""
        with pytest.raises(TypeError, match="positional"):
            Resolution(320, 448)

    @pytest.mark.parametrize("field", ["height", "width"])
    @pytest.mark.parametrize("value", [True, 320.0, "320", 0, -1])
    def test_rejects_invalid_side(self, field: str, value: Any) -> None:
        """The error identifies the invalid side and its value."""
        sides = {"height": 320, "width": 448, field: value}
        with pytest.raises(ValueError, match=rf"{field}.*{value!r}"):
            Resolution(**sides)

    def test_stores_plain_integers(self) -> None:
        """Integer scalars become Python integers on the instance itself."""
        size = Resolution(height=np.int32(320), width=np.int64(448))
        assert (size.height, size.width) == (320, 448)
        assert type(size.height) is int and type(size.width) is int


class TestAsPair:
    """``as_pair`` reads a side length as a square and keeps the order of a pair."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(384, (384, 384), id="int"),
            pytest.param((320, 448), (320, 448), id="tuple"),
            pytest.param(Resolution(width=448, height=320), (320, 448), id="named"),
            pytest.param([448, 320], (448, 320), id="list"),
            pytest.param(np.int64(384), (384, 384), id="numpy-int"),
            pytest.param((np.int32(320), torch.tensor(448)), (320, 448), id="numpy-and-torch-ints"),
        ],
    )
    def test_returns_height_width_tuple(self, value: Any, expected: tuple[int, int]) -> None:
        """A side length becomes a square; a pair stays in ``(height, width)`` order, as plain ints."""
        pair = as_pair(value)

        assert pair == expected
        assert [type(side) for side in pair] == [int, int]

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param((320.75, 448), id="float-item"),
            pytest.param((320.0, 448), id="integral-float-item"),
            pytest.param(("320", "448"), id="string-items"),
            pytest.param((True, 448), id="bool-item"),
            pytest.param((320, False), id="false-item"),
            pytest.param((320, None), id="none-item"),
            pytest.param(True, id="bool"),
            pytest.param(torch.tensor(True), id="torch-bool"),
            pytest.param(torch.tensor([True]), id="torch-one-element-bool"),
            pytest.param((torch.tensor(True), 448), id="torch-bool-item"),
            # Before NumPy 2.3 operator.index reads a NumPy boolean as 0 or 1; from 2.3 it raises.
            pytest.param(np.bool_(True), id="numpy-bool"),
            pytest.param((320, np.bool_(True)), id="numpy-bool-item"),
            # A scalar that is not an integer is refused, an integral float included.
            448.0,
            320.75,
            None,
            # Only a tuple or list can supply two side lengths.
            pytest.param((320,), id="one-item"),
            pytest.param((320, 448, 3), id="three-items"),
            pytest.param("64", id="two-character-string"),
            pytest.param(b" @", id="two-bytes"),
            pytest.param({32: 0, 64: 0}, id="dict-with-two-integer-keys"),
            pytest.param({32, 64}, id="set-with-two-integers"),
            pytest.param(np.array([320, 448]), id="numpy-array"),
        ],
    )
    def test_rejects_non_integer_sides_and_non_pairs(self, value: Any) -> None:
        """Only an int or a pair of ints is a size: a float is not truncated and a bool is not read as 0 or 1."""
        with pytest.raises(ValueError, match="Expected an int or a"):
            as_pair(value)

    @pytest.mark.parametrize("value", [0, -16, (320, 0), (-320, 448)])
    def test_rejects_non_positive_sizes(self, value: Any) -> None:
        """Every side must be positive."""
        with pytest.raises(ValueError, match="must be positive"):
            as_pair(value)
