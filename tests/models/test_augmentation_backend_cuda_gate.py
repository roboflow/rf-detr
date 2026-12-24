# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""CUDA gating of the Kornia pick in ``AugmentationBackend.from_str``."""

from unittest.mock import patch

import pytest

from rfdetr.config import AugmentationBackend


def _only_albumentations_missing(self: AugmentationBackend) -> bool:
    """Report every backend as available except Albumentations (a Kornia-only install).

    Examples:
        >>> _only_albumentations_missing(AugmentationBackend.KORNIA)
        True
        >>> _only_albumentations_missing(AugmentationBackend.ALBU)
        False
    """
    return self is not AugmentationBackend.ALBU


class TestFromStrKorniaCudaGate:
    """``"cpu"``/``"auto"`` pick Kornia only with CUDA, since the Kornia training path refuses to run without it."""

    @pytest.mark.parametrize(
        "value, has_cuda, expected",
        [
            ("cpu", False, AugmentationBackend.TV),
            ("auto", False, AugmentationBackend.TV),
            ("cpu", True, AugmentationBackend.KORNIA),
            ("auto", True, AugmentationBackend.KORNIA),
        ],
    )
    @patch.object(AugmentationBackend, "_is_available", _only_albumentations_missing)
    def test_kornia_only_install_resolves_by_cuda(self, value, has_cuda, expected):
        """With Kornia installed and Albumentations missing, the sentinels pick Kornia only when CUDA is available.

        Without CUDA they fall back to torchvision: resolving to Kornia there made dataset construction raise a CUDA
        ``RuntimeError`` on CPU-only hosts that happen to have Kornia installed, although the user never asked for GPU
        augmentation. The CUDA gate must not change what CUDA hosts already get.
        """
        resolved = AugmentationBackend.from_str(value, has_cuda=has_cuda)

        assert resolved is expected
