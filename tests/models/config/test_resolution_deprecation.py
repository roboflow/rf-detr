# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Tests for the deprecated conversion of a ``float`` or ``str`` resolution, which v1.13 accepted."""

from __future__ import annotations

import warnings

import pytest
from pydantic import ValidationError

from rfdetr.config import RFDETRNanoConfig


class TestLegacyResolutionConversion:
    """An integral ``float`` or a numeric string still builds the ``int`` config, with a deprecation warning."""

    @pytest.mark.parametrize("resolution", [384.0, "384"])
    def test_converts_to_int_side(self, resolution: float | str) -> None:
        """``384.0`` and ``"384"`` give the same config as ``384``, positional grid included."""
        with pytest.warns(FutureWarning):
            config = RFDETRNanoConfig(resolution=resolution, pretrain_weights=None)

        assert type(config.resolution) is int
        assert config.resolution == 384
        assert config.positional_encoding_size == 24

    @pytest.mark.parametrize("resolution", [384.0, "384"])
    def test_warning_names_replacement_and_removal_version(self, resolution: float | str) -> None:
        """The warning tells the caller to pass an ``int`` or a pair and when the conversion stops."""
        with pytest.warns(FutureWarning, match=r"will raise an error in v1\.17\.0\. Pass an int \(384\) or a"):
            RFDETRNanoConfig(resolution=resolution, pretrain_weights=None)

    @pytest.mark.parametrize(
        ("overrides", "expected_grid"),
        [
            pytest.param({}, 24, id="derived-grid"),
            pytest.param({"positional_encoding_size": 20}, 20, id="explicit-grid"),
        ],
    )
    def test_assignment_converts_with_warning(self, overrides: dict[str, int], expected_grid: int) -> None:
        """Assigning a numeric string updates a derived grid and preserves an explicitly supplied one."""
        config = RFDETRNanoConfig(resolution=320, pretrain_weights=None, **overrides)

        with pytest.warns(FutureWarning, match="deprecated since v1.14.0"):
            config.resolution = "384"

        assert config.resolution == 384
        assert config.positional_encoding_size == expected_grid

    def test_int_resolution_does_not_warn(self) -> None:
        """An ``int`` resolution builds without any deprecation warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            config = RFDETRNanoConfig(resolution=384, pretrain_weights=None)

        assert config.resolution == 384

    @pytest.mark.parametrize("resolution", [True, 384.5, "384px", float("nan")])
    def test_non_integer_value_still_raises(self, resolution: bool | float | str) -> None:
        """A ``bool``, a fractional ``float`` and a non-numeric string are not sizes and raise without a warning."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(ValidationError, match="Expected an int or a"):
                RFDETRNanoConfig(resolution=resolution, pretrain_weights=None)

    def test_converted_side_is_still_checked_for_sign(self) -> None:
        """A converted ``"-384"`` is refused like ``-384`` after the warning."""
        with pytest.warns(FutureWarning), pytest.raises(ValidationError, match="Sizes must be positive"):
            RFDETRNanoConfig(resolution="-384", pretrain_weights=None)
