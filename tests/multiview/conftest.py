# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Synthetic camera and scene shared by the multi-view tests."""

# Camera geometry names its rotation R; keep it recognisable.

from __future__ import annotations

import numpy as np
import pytest

from rfdetr._multiview.common import Camera
from rfdetr._multiview.pnp import rotation


@pytest.fixture
def camera() -> Camera:
    """A tilted camera with mild lens distortion looking at the origin from 6 m.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> camera  # doctest: +SKIP
    """
    rotation_matrix = rotation(np.array([0.3, -0.2, 0.1]))
    return Camera(
        intrinsics=np.array([[1400.0, 0.0, 960.0], [0.0, 1400.0, 540.0], [0.0, 0.0, 1.0]]),
        distortion=np.array([-0.2, 0.05, 0.001, -0.001, 0.0]),
        rotation=rotation_matrix,
        translation=np.array([100.0, -200.0, 6000.0]),
    )


@pytest.fixture
def scene(camera: Camera) -> tuple[np.ndarray, np.ndarray]:
    """Forty 3D joints in millimetres inside the camera's view and their exact distorted pixels.

    Examples:
        A pytest fixture, injected by name, so the example is skipped.

        >>> scene  # doctest: +SKIP
    """
    points = np.random.default_rng(0).uniform([-800, -900, -400], [800, 900, 400], size=(40, 3))
    return points, camera.project(points)
