# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Shared primitives of the multi-camera cookbooks: the camera model, the per-keypoint error model and paired
statistics.

The camera is a pinhole with OpenCV radial-tangential distortion, in NumPy.

RF-DETR Keypoint's ``key_points.data["covariance"]`` is the inverse of the learned precision, in pixels, **per unit box
area**: the training loss divides the squared Mahalanobis distance by the normalized area of the target box, so the true
error covariance in image coordinates is ``covariance * box_area / (width * height)``. :func:`rescale_covariance`
applies that factor, and every weighting row takes the rescaled covariance.

The statistics compare error ladders: geometric means and a cluster bootstrap of their paired ratio.
"""

# Camera geometry names its matrices K (intrinsics) and R (rotation); keep them recognisable.
# ruff: noqa: N806

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


def distort(xn: NDArray[np.float64], dist: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply OpenCV radial-tangential distortion to normalized coordinates.

    Args:
        xn: Undistorted normalized coordinates, shape ``(..., 2)``.
        dist: Distortion coefficients ``(k1, k2, p1, p2, k3)``.

    Returns:
        Distorted normalized coordinates, shape ``(..., 2)``.

    Examples:
        >>> import numpy as np
        >>> distort(np.array([0.1, 0.2]), np.zeros(5))
        array([0.1, 0.2])
    """
    k1, k2, p1, p2, k3 = dist
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    return np.stack(
        [x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y],
        -1,
    )


def distort_jacobian(xn: NDArray[np.float64], dist: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the Jacobian of :func:`distort` with respect to the undistorted coordinates.

    Args:
        xn: Undistorted normalized coordinates, shape ``(..., 2)``.
        dist: Distortion coefficients ``(k1, k2, p1, p2, k3)``.

    Returns:
        Jacobians, shape ``(..., 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> distort_jacobian(np.array([0.1, 0.2]), np.zeros(5))
        array([[1., 0.],
               [0., 1.]])
    """
    k1, k2, p1, p2, k3 = dist
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    dradial = k1 + 2 * k2 * r2 + 3 * k3 * r2**2
    jac = np.empty(xn.shape[:-1] + (2, 2))
    jac[..., 0, 0] = radial + 2 * x * x * dradial + 2 * p1 * y + 6 * p2 * x
    jac[..., 0, 1] = 2 * x * y * dradial + 2 * p1 * x + 2 * p2 * y
    jac[..., 1, 0] = jac[..., 0, 1]
    jac[..., 1, 1] = radial + 2 * y * y * dradial + 6 * p1 * y + 2 * p2 * x
    return jac


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with OpenCV distortion.

    World points map to the camera frame as ``R @ X + t``. World and ``t`` share one unit (millimetres for Panoptic).

    Attributes:
        K: Intrinsic matrix, shape ``(3, 3)``.
        dist: Distortion coefficients ``(k1, k2, p1, p2, k3)``.
        R: World-to-camera rotation, shape ``(3, 3)``.
        t: World-to-camera translation, shape ``(3,)``.

    Examples:
        >>> import numpy as np
        >>> camera = Camera(K=np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]]), dist=np.zeros(5), R=np.eye(3),
        ...                 t=np.array([0.0, 0.0, 10.0]))
        >>> camera.project(np.array([[1.0, 2.0, 0.0]]))
        array([[60., 70.]])
        >>> camera.centre.tolist()
        [0.0, 0.0, -10.0]
    """

    K: NDArray[np.float64]
    dist: NDArray[np.float64]
    R: NDArray[np.float64]
    t: NDArray[np.float64]

    @property
    def extrinsic(self) -> NDArray[np.float64]:
        """The ``[R | t]`` matrix, shape ``(3, 4)``."""
        return np.concatenate([self.R, self.t.reshape(3, 1)], axis=1)

    @property
    def centre(self) -> NDArray[np.float64]:
        """The camera centre in world coordinates, ``-R^T t``."""
        return np.asarray(-self.R.T @ self.t, dtype=np.float64)

    def project(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project world points to distorted pixels.

        Args:
            points: World points, shape ``(..., 3)``.

        Returns:
            Pixel coordinates, shape ``(..., 2)``.
        """
        cam = points @ self.R.T + self.t
        xd = distort(cam[..., :2] / cam[..., 2:3], self.dist)
        K = self.K
        return np.stack([K[0, 0] * xd[..., 0] + K[0, 1] * xd[..., 1] + K[0, 2], K[1, 1] * xd[..., 1] + K[1, 2]], -1)

    def undistort(self, pixels: NDArray[np.float64], iterations: int = 20) -> NDArray[np.float64]:
        """Convert pixels to undistorted normalized coordinates by Newton steps on the distortion map.

        Args:
            pixels: Pixel coordinates, shape ``(..., 2)``.
            iterations: Newton iterations.

        Returns:
            Undistorted normalized coordinates, shape ``(..., 2)``.

        Examples:
            >>> import numpy as np
            >>> camera = Camera(K=np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]]),
            ...                 dist=np.array([0.1, 0.0, 0.0, 0.0, 0.0]), R=np.eye(3), t=np.array([0.0, 0.0, 10.0]))
            >>> point = np.array([[1.0, 2.0, 0.0]])
            >>> bool(np.allclose(camera.undistort(camera.project(point)), point[:, :2] / 10.0))
            True
        """
        K = self.K
        yd = (pixels[..., 1] - K[1, 2]) / K[1, 1]
        xd = np.stack([(pixels[..., 0] - K[0, 2] - K[0, 1] * yd) / K[0, 0], yd], -1)
        xn = xd.copy()
        for _ in range(iterations):
            step = np.linalg.solve(distort_jacobian(xn, self.dist), (distort(xn, self.dist) - xd)[..., None])
            xn = xn - step[..., 0]
        return np.asarray(xn, dtype=np.float64)

    def pixel_jacobian(self, xn: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return ``d pixels / d undistorted normalized coordinates`` at ``xn``, shape ``(..., 2, 2)``."""
        return np.asarray(
            np.array([[self.K[0, 0], self.K[0, 1]], [0.0, self.K[1, 1]]]) @ distort_jacobian(xn, self.dist),
            dtype=np.float64,
        )


#: Median of a chi-square variable with two degrees of freedom: the median squared Mahalanobis distance of a
#: calibrated 2D error.
CHI2_MEDIAN: float = 2 * float(np.log(2))
#: Variance added to every pixel covariance (px^2) so no single keypoint gets unbounded weight.
FLOOR: float = 0.25
#: Rows of the weighting ladder, from the most naive to the model's own. ``confidence`` divides the identity by the
#: per-keypoint findable probability, the confidence a standard pose model offers; ``permuted`` is the control that
#: keeps the covariances and breaks which keypoint gets which.
WEIGHTINGS: tuple[str, ...] = ("unweighted", "confidence", "isotropic", "covariance", "permuted")


def rescale_covariance(
    covariance: NDArray[np.floating],
    boxes: NDArray[np.floating],
    image_size: tuple[int, int],
) -> NDArray[np.float64]:
    """Turn RF-DETR's per-unit-area covariance into a pixel covariance.

    Args:
        covariance: ``key_points.data["covariance"]``, shape ``(N, K, 2, 2)``.
        boxes: Detection boxes ``key_points.data["xyxy"]`` in pixels, shape ``(N, 4)``.
        image_size: ``(width, height)`` of the image the boxes live in.

    Returns:
        Pixel covariances, shape ``(N, K, 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> covariance = np.array([[[[4.0, 0.0], [0.0, 4.0]]]])
        >>> box = np.array([[0.0, 0.0, 50.0, 100.0]])
        >>> rescale_covariance(covariance, box, (100, 200))[0, 0]
        array([[1., 0.],
               [0., 1.]])
    """
    width, height = image_size
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / (width * height)
    return np.asarray(covariance, dtype=np.float64) * area[:, None, None, None]


def permuted_covariance(
    covariance: NDArray[np.float64],
    area: NDArray[np.float64],
    joint: NDArray[np.int64],
    seed: int = 0,
) -> NDArray[np.float64]:
    """Shuffle covariances among observations of the same joint, rescaled to each observation's own box area.

    Keeps each joint's distribution of sizes and shapes and breaks which observation gets which, the control for
    "the signal belongs to this keypoint in this image".

    Args:
        covariance: Pixel covariances, shape ``(N, 2, 2)``.
        area: Box area of each observation (any positive unit), shape ``(N,)``.
        joint: Joint index of each observation, shape ``(N,)``.
        seed: Seed of the shuffle.

    Returns:
        Shuffled pixel covariances, shape ``(N, 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> covariance = np.stack([np.eye(2) * v for v in (1.0, 2.0, 3.0, 4.0)])
        >>> shuffled = permuted_covariance(covariance, np.ones(4), np.array([0, 0, 1, 1]))
        >>> sorted(shuffled[:2, 0, 0].tolist()), sorted(shuffled[2:, 0, 0].tolist())
        ([1.0, 2.0], [3.0, 4.0])
    """
    rng = np.random.default_rng(seed)
    unit = covariance / np.clip(area, 1e-9, None)[:, None, None]
    out = covariance.copy()
    for value in np.unique(joint):
        rows = np.flatnonzero(joint == value)
        out[rows] = unit[rng.permutation(rows)] * area[rows, None, None]
    return np.asarray(out, dtype=np.float64)


def pixel_covariance(
    weighting: str,
    covariance: NDArray[np.float64],
    confidence: NDArray[np.float64],
    area: NDArray[np.float64],
    joint: NDArray[np.int64],
    seed: int = 0,
) -> NDArray[np.float64]:
    """Return the pixel covariance a :data:`WEIGHTINGS` row assigns to each observation.

    Args:
        weighting: One of :data:`WEIGHTINGS`.
        covariance: Pixel covariances from :func:`rescale_covariance`, shape ``(N, 2, 2)``.
        confidence: Per-keypoint findable probability, shape ``(N,)``.
        area: Box area of each observation, shape ``(N,)``, used only by ``permuted``.
        joint: Joint index of each observation, shape ``(N,)``, used only by ``permuted``.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        Pixel covariances including the :data:`FLOOR`, shape ``(N, 2, 2)``.

    Raises:
        ValueError: If ``weighting`` is not one of :data:`WEIGHTINGS`.

    Examples:
        >>> import numpy as np
        >>> covariance = np.array([[[4.0, 0.0], [0.0, 2.0]]])
        >>> pixel_covariance("isotropic", covariance, np.ones(1), np.ones(1), np.zeros(1, dtype=int))[0]
        array([[3.25, 0.  ],
               [0.  , 3.25]])
    """
    eye = np.eye(2)
    if weighting == "unweighted":
        out = np.broadcast_to(eye, covariance.shape).copy()
    elif weighting == "confidence":
        out = eye / np.clip(confidence, 1e-3, None)[:, None, None]
    elif weighting == "isotropic":
        out = (np.trace(covariance, axis1=-2, axis2=-1) / 2)[:, None, None] * eye
    elif weighting == "covariance":
        out = covariance.copy()
    elif weighting == "permuted":
        out = permuted_covariance(covariance, area, joint, seed)
    else:
        raise ValueError(f"unknown weighting {weighting!r}; expected one of {WEIGHTINGS}")
    return np.asarray(out + FLOOR * eye, dtype=np.float64)


def normalized_precision(
    pixel_cov: NDArray[np.float64],
    xn: NDArray[np.float64],
    camera: Camera,
) -> NDArray[np.float64]:
    """Move pixel covariances to undistorted normalized coordinates as inverse covariances.

    Computes ``J^T C^-1 J`` with ``J = d pixels / d normalized`` at each observation.

    Args:
        pixel_cov: Pixel covariances, shape ``(N, 2, 2)``.
        xn: Undistorted normalized observations, shape ``(N, 2)``.
        camera: The camera that produced the observations.

    Returns:
        Precisions in normalized coordinates, shape ``(N, 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> from rfdetr._multiview.common import Camera
        >>> camera = Camera(K=np.diag([100.0, 100.0, 1.0]), dist=np.zeros(5), R=np.eye(3), t=np.zeros(3))
        >>> normalized_precision(np.eye(2)[None], np.zeros((1, 2)), camera)[0]
        array([[10000.,     0.],
               [    0., 10000.]])
    """
    jac = camera.pixel_jacobian(xn)
    return np.asarray(np.swapaxes(jac, -1, -2) @ np.linalg.inv(pixel_cov) @ jac, dtype=np.float64)


def geometric_mean(errors: NDArray[np.float64]) -> float:
    """Return ``exp(mean(log(errors)))``, the typical error, robust to the few problems that fail badly.

    Args:
        errors: Positive errors.

    Returns:
        Their geometric mean.

    Examples:
        >>> round(geometric_mean(np.array([1.0, 100.0])), 6)
        10.0
    """
    return float(10 ** np.mean(np.log10(errors)))


def paired_ratio(
    first: NDArray[np.float64],
    second: NDArray[np.float64],
    clusters: NDArray[Any],
    rounds: int = 1000,
    seed: int = 0,
) -> dict[str, float | tuple[float, float]]:
    """Return the ratio of the geometric means of paired errors with a 95% cluster-bootstrap interval.

    Problems of one frame share the same people, so the bootstrap resamples whole clusters, not single problems.

    Args:
        first: Errors of the first method, shape ``(S,)``.
        second: Errors of the second method on the same problems, shape ``(S,)``.
        clusters: Cluster label of every problem (for example the frame), shape ``(S,)``.
        rounds: Bootstrap resamples.
        seed: Seed of the resampling.

    Returns:
        ``{"ratio": ..., "ci": (low, high)}``. A ratio below one means ``first`` is better; the difference counts
        when the interval excludes one.

    Examples:
        >>> first = np.array([1.0, 2.0, 1.5, 2.5]); second = 2 * first
        >>> out = paired_ratio(first, second, np.array([0, 0, 1, 1]), rounds=50)
        >>> round(out["ratio"], 6), tuple(round(q, 6) for q in out["ci"])
        (0.5, (0.5, 0.5))
    """
    keys, inverse = np.unique(clusters, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(keys))
    draws = np.random.default_rng(seed).integers(0, len(keys), (rounds, len(keys)))
    delta = np.bincount(inverse, weights=np.log10(first) - np.log10(second), minlength=len(keys))
    boot = delta[draws].sum(1) / counts[draws].sum(1)
    return {
        "ratio": float(10 ** (delta.sum() / counts.sum())),
        "ci": (float(10 ** np.quantile(boot, 0.025)), float(10 ** np.quantile(boot, 0.975))),
    }
