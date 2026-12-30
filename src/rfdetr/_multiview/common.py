# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Provide the camera geometry, observation weights and paired statistics for the multi-camera cookbooks.

Purpose: Compare pose and rig fits that use different keypoint weightings. Scope: Pinhole cameras with OpenCV radial-
tangential distortion, covariance transforms and cluster bootstrap statistics. Usage: Construct a Camera from
calibration, then project world points or undistort pixels and propagate covariance. Outputs: NumPy coordinates,
precisions, Student-t weights and paired error summaries. Failure: Camera rejects nonzero intrinsic skew because OpenCV
ignores it. Projection and undistortion require OpenCV. Used by: The camera-pose and rig self-calibration cookbooks and
their solvers.

RF-DETR Keypoint's ``key_points.data["covariance"]`` is the inverse of the learned precision, in pixels, **per unit box
area**: the training loss divides the squared Mahalanobis distance by the normalized area of the target box, so the true
error covariance in image coordinates is ``covariance * box_area / (width * height)``. :func:`rescale_covariance`
applies that factor, and every weighting row takes the rescaled covariance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

__doctest_requires__ = {
    ("Camera.project", "Camera.undistort"): ["cv2"],
    "draw_covariance_ellipses": ["matplotlib"],
    "kind_legend": ["matplotlib"],
}


def distort_jacobian(normalized: NDArray[np.float64], distortion: NDArray[np.float64]) -> NDArray[np.float64]:
    """Differentiate the radial-tangential distortion map with respect to the undistorted coordinates.

    Args:
        normalized: Undistorted normalized coordinates, shape ``(..., 2)``.
        distortion: Distortion coefficients ``(k1, k2, p1, p2, k3)``.

    Returns:
        Jacobians, shape ``(..., 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> distort_jacobian(np.array([0.1, 0.2]), np.zeros(5))
        array([[1., 0.],
               [0., 1.]])
    """
    radial_1, radial_2, tangential_1, tangential_2, radial_3 = distortion
    horizontal, vertical = normalized[..., 0], normalized[..., 1]
    radius_squared = horizontal * horizontal + vertical * vertical
    radial = 1 + radial_1 * radius_squared + radial_2 * radius_squared**2 + radial_3 * radius_squared**3
    radial_derivative = radial_1 + 2 * radial_2 * radius_squared + 3 * radial_3 * radius_squared**2
    jacobian = np.empty(normalized.shape[:-1] + (2, 2))
    jacobian[..., 0, 0] = (
        radial + 2 * horizontal**2 * radial_derivative + 2 * tangential_1 * vertical + 6 * tangential_2 * horizontal
    )
    jacobian[..., 0, 1] = (
        2 * horizontal * vertical * radial_derivative + 2 * tangential_1 * horizontal + 2 * tangential_2 * vertical
    )
    jacobian[..., 1, 0] = jacobian[..., 0, 1]
    jacobian[..., 1, 1] = (
        radial + 2 * vertical**2 * radial_derivative + 6 * tangential_1 * vertical + 2 * tangential_2 * horizontal
    )
    return jacobian


@dataclass(frozen=True)
class Camera:
    """Pinhole camera with OpenCV distortion.

    World points map to the camera frame as ``rotation @ point + translation``. World and ``translation`` share one
    unit (millimetres for Panoptic).

    Attributes:
        intrinsics: Intrinsic matrix, shape ``(3, 3)``.
        distortion: Distortion coefficients ``(k1, k2, p1, p2, k3)``.
        rotation: World-to-camera rotation, shape ``(3, 3)``.
        translation: World-to-camera translation, shape ``(3,)``.

    Examples:
        >>> import numpy as np
        >>> camera = Camera(intrinsics=np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]]), distortion=np.zeros(5),
        ...                 rotation=np.eye(3), translation=np.array([0.0, 0.0, 10.0]))
        >>> camera.centre.tolist()
        [0.0, 0.0, -10.0]
    """

    intrinsics: NDArray[np.float64]
    distortion: NDArray[np.float64]
    rotation: NDArray[np.float64]
    translation: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Reject intrinsics with skew, which OpenCV ignores in its projection routines."""
        if self.intrinsics[0, 1] != 0:
            raise ValueError("nonzero intrinsic skew is unsupported")

    @property
    def centre(self) -> NDArray[np.float64]:
        """The camera centre in world coordinates, ``-rotation^T translation``."""
        return np.asarray(-self.rotation.T @ self.translation, dtype=np.float64)

    def project(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """Project world points to distorted pixels.

        Args:
            points: World points, shape ``(..., 3)``.

        Returns:
            Pixel coordinates, shape ``(..., 2)``.

        Examples:
            >>> camera = Camera(np.diag([100.0, 100.0, 1.0]), np.zeros(5), np.eye(3), np.array([0.0, 0.0, 10.0]))
            >>> camera.project(np.array([1.0, 2.0, 0.0]))
            array([10., 20.])
        """
        import cv2

        output_shape = points.shape[:-1] + (2,)
        if points.size == 0:
            return np.empty(output_shape, dtype=np.float64)

        rotation_vector = cv2.Rodrigues(self.rotation)[0]
        projected = cv2.projectPoints(
            np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 3),
            rotation_vector,
            self.translation,
            self.intrinsics,
            self.distortion,
        )[0]
        return np.asarray(projected, dtype=np.float64).reshape(output_shape)

    def undistort(self, pixels: NDArray[np.float64]) -> NDArray[np.float64]:
        """Convert distorted pixels to normalized camera coordinates.

        Args:
            pixels: Pixel coordinates, shape ``(..., 2)``.

        Returns:
            Undistorted normalized coordinates, shape ``(..., 2)``.

        Raises:
            ValueError: If forward projection of the estimated inverse differs by more than one millionth of a pixel.
                OpenCV's iterative inverse can stop short of that under strong pincushion distortion (a large
                positive radial coefficient), so such a pixel can be rejected even where the lens model has an
                inverse.

        Examples:
            >>> camera = Camera(intrinsics=np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]]),
            ...                 distortion=np.array([0.1, 0.0, 0.0, 0.0, 0.0]), rotation=np.eye(3),
            ...                 translation=np.array([0.0, 0.0, 10.0]))
            >>> point = np.array([[1.0, 2.0, 0.0]])
            >>> bool(np.allclose(camera.undistort(camera.project(point)), point[:, :2] / 10.0))
            True
        """
        import cv2

        if pixels.size == 0:
            return np.empty(pixels.shape, dtype=np.float64)

        points = np.ascontiguousarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
        criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-12)
        opencv: Any = cv2  # the stubs of OpenCV 4 and 5 each lack one of the two calls below
        if hasattr(opencv, "undistortPointsIter"):  # OpenCV 4 takes the stopping criteria in a separate function
            normalized = opencv.undistortPointsIter(points, self.intrinsics, self.distortion, None, None, criteria)
        else:  # OpenCV 5 removed it and gave undistortPoints a criteria argument
            normalized = opencv.undistortPoints(points, self.intrinsics, self.distortion, criteria=criteria)
        # OpenCV reports its last iterate even when the inverse did not converge.
        rays = np.column_stack((normalized.reshape(-1, 2), np.ones(len(points))))
        origin = np.zeros(3)
        projected = cv2.projectPoints(rays, origin, origin, self.intrinsics, self.distortion)[0]
        if not np.allclose(projected, points, rtol=0.0, atol=1e-6):
            raise ValueError("Camera undistortion did not converge to within 1e-6 pixels.")
        return np.asarray(normalized, dtype=np.float64).reshape(pixels.shape)

    def pixel_jacobian(self, normalized: NDArray[np.float64]) -> NDArray[np.float64]:
        """Differentiate the pixel coordinates with respect to the undistorted coordinates.

        Args:
            normalized: Undistorted normalized coordinates, shape ``(..., 2)``.

        Returns:
            Jacobians, shape ``(..., 2, 2)``.

        Examples:
            >>> camera = Camera(np.diag([100.0, 200.0, 1.0]), np.zeros(5), np.eye(3), np.zeros(3))
            >>> camera.pixel_jacobian(np.zeros(2)).tolist()
            [[100.0, 0.0], [0.0, 200.0]]
        """
        focal_lengths = np.diag(self.intrinsics)[:2]
        return np.diag(focal_lengths) @ distort_jacobian(normalized, self.distortion)


#: Median of a chi-square variable with two degrees of freedom: the median squared Mahalanobis distance of a
#: calibrated 2D error.
CHI2_MEDIAN: float = 2 * float(np.log(2))
#: Variance added to every pixel covariance (px^2) so no single keypoint gets unbounded weight.
FLOOR: float = 0.25
#: Smallest error the log-scale summaries resolve, in the unit of the errors. A smaller error, an exact zero included,
#: counts as this value, so a perfect fit keeps a finite logarithm and two perfect fits tie.
ERROR_FLOOR: float = 1e-6
#: Rows of the weighting ladder, from the most naive to the model's own. ``confidence`` divides the identity by the
#: per-keypoint findable probability, the confidence a standard pose model offers; ``permuted`` is the control that
#: keeps the covariances and breaks which keypoint gets which.
WEIGHTINGS: tuple[str, ...] = ("unweighted", "confidence", "isotropic", "covariance", "permuted")


def rotation_error(rotations: NDArray[np.float64], reference_rotations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Measure the angular error between estimated and reference rotations.

    Args:
        rotations: Estimated rotation matrices, shape ``(..., 3, 3)``.
        reference_rotations: Reference matrices with broadcastable leading dimensions.

    Returns:
        Angles of the relative rotations, in degrees, with the broadcast leading shape.

    Examples:
        >>> quarter_turn = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        >>> round(float(rotation_error(quarter_turn, np.eye(3))), 6)
        90.0
    """
    relative = rotations @ np.swapaxes(reference_rotations, -1, -2)
    if relative.size == 0:
        return np.empty(relative.shape[:-2], dtype=np.float64)
    angles = Rotation.from_matrix(relative.reshape(-1, 3, 3)).magnitude()
    return np.asarray(np.degrees(angles), dtype=np.float64).reshape(relative.shape[:-2])


def student_t_weight(distance: NDArray[np.float64], nu: float) -> NDArray[np.float64]:
    """Downweight outlying reprojection errors for one problem using the Student-t model.

    Args:
        distance: Squared Mahalanobis distances of the used observations, shape ``(m,)``.
        nu: Finite Student-t degrees of freedom.

    Returns:
        One weight per distance, with the scale estimated from the median distance.

    Examples:
        >>> student_t_weight(np.zeros(2), nu=2.0)
        array([2., 2.])
    """
    if distance.size == 0:
        return np.empty(0, dtype=np.float64)
    scale = max(float(np.median(distance)) / CHI2_MEDIAN, 1e-12)
    return (nu + 2) / (nu + distance / scale)


def rescale_covariance(
    covariance: NDArray[np.floating], boxes: NDArray[np.floating], image_size: tuple[int, int]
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
    pixel_covariance: NDArray[np.float64] = np.asarray(covariance, dtype=np.float64) * area[:, None, None, None]
    return pixel_covariance


def permuted_covariance(
    covariance: NDArray[np.float64], area: NDArray[np.float64], joint: NDArray[np.int64], seed: int = 0
) -> NDArray[np.float64]:
    """Shuffle covariances among observations of the same joint, rescaled to each observation's own box area.

    Keeps each joint's covariance shapes and sizes per unit box area, rescaled to the box of the observation that
    receives them, and breaks which observation gets which: the control for "the signal belongs to this keypoint in
    this image". Pixel sizes change with the receiving box.

    Args:
        covariance: Pixel covariances, shape ``(N, 2, 2)``.
        area: Box area of each observation (any positive unit), shape ``(N,)``.
        joint: Joint index of each observation, shape ``(N,)``.
        seed: Seed of the shuffle.

    Returns:
        Shuffled pixel covariances, shape ``(N, 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> covariance = np.stack([np.eye(2) * variance for variance in (1.0, 2.0, 3.0, 4.0)])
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
    pixel_cov: NDArray[np.float64], normalized: NDArray[np.float64], camera: Camera
) -> NDArray[np.float64]:
    """Move pixel covariances to undistorted normalized coordinates as inverse covariances.

    Computes ``J^T C^-1 J`` with ``J = d pixels / d normalized`` at each observation.

    Args:
        pixel_cov: Pixel covariances, shape ``(N, 2, 2)``.
        normalized: Undistorted normalized observations, shape ``(N, 2)``.
        camera: The camera that produced the observations.

    Returns:
        Precisions in normalized coordinates, shape ``(N, 2, 2)``.

    Examples:
        >>> import numpy as np
        >>> from rfdetr._multiview.common import Camera
        >>> camera = Camera(intrinsics=np.diag([100.0, 100.0, 1.0]), distortion=np.zeros(5), rotation=np.eye(3),
        ...                 translation=np.zeros(3))
        >>> normalized_precision(np.eye(2)[None], np.zeros((1, 2)), camera)[0]
        array([[10000.,     0.],
               [    0., 10000.]])
    """
    jac = camera.pixel_jacobian(normalized)
    return np.asarray(np.swapaxes(jac, -1, -2) @ np.linalg.inv(pixel_cov) @ jac, dtype=np.float64)


def geometric_mean(errors: NDArray[np.float64]) -> float:
    """Return ``exp(mean(log(errors)))``, the typical error, robust to the few problems that fail badly.

    Args:
        errors: Non-negative errors. An error below :data:`ERROR_FLOOR` counts as :data:`ERROR_FLOOR`.

    Returns:
        Their geometric mean.

    Examples:
        >>> round(geometric_mean(np.array([1.0, 100.0])), 6)
        10.0
    """
    return float(10 ** np.mean(np.log10(np.clip(errors, ERROR_FLOOR, None))))


class PairedRatio(NamedTuple):
    """Summarize a paired error ratio and its confidence interval.

    Attributes:
        ratio: Ratio of the geometric means of the paired errors.
        low: Lower endpoint of the 95% confidence interval.
        high: Upper endpoint of the 95% confidence interval.
    """

    ratio: float
    low: float
    high: float


def paired_ratio(
    first: NDArray[np.float64], second: NDArray[np.float64], clusters: NDArray[Any], rounds: int = 1000, seed: int = 0
) -> PairedRatio:
    """Return the ratio of the geometric means of paired errors with a 95% cluster-bootstrap interval.

    Problems of one frame share the same people, so the bootstrap resamples whole clusters, not single problems. An
    error below :data:`ERROR_FLOOR` counts as :data:`ERROR_FLOOR`, so two exact fits of one problem tie.

    Args:
        first: Non-negative errors of the first method, shape ``(S,)``.
        second: Non-negative errors of the second method on the same problems, shape ``(S,)``.
        clusters: Cluster label of every problem (for example the frame), shape ``(S,)``.
        rounds: Bootstrap resamples.
        seed: Seed of the resampling.

    Returns:
        The ratio and the lower and upper confidence limits. A ratio below one favors ``first``. The difference
        counts when the interval excludes one.

    Examples:
        >>> first = np.array([1.0, 2.0, 1.5, 2.5])
        >>> second = 2 * first
        >>> out = paired_ratio(first, second, np.array([0, 0, 1, 1]), rounds=50)
        >>> round(out.ratio, 6), round(out.low, 6), round(out.high, 6)
        (0.5, 0.5, 0.5)
    """
    keys, inverse = np.unique(clusters, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(keys))
    draws = np.random.default_rng(seed).integers(0, len(keys), (rounds, len(keys)))
    log_ratio = np.log10(np.clip(first, ERROR_FLOOR, None)) - np.log10(np.clip(second, ERROR_FLOOR, None))
    delta = np.bincount(inverse, weights=log_ratio, minlength=len(keys))
    boot = delta[draws].sum(1) / counts[draws].sum(1)
    return PairedRatio(
        ratio=float(10 ** (delta.sum() / counts.sum())),
        low=float(10 ** np.quantile(boot, 0.025)),
        high=float(10 ** np.quantile(boot, 0.975)),
    )


def paired_ratio_text(first: NDArray[np.float64], second: NDArray[np.float64], clusters: NDArray[Any]) -> str:
    """Format the ratio and bootstrap interval of paired errors as a table cell.

    Examples:
        >>> paired_ratio_text(np.array([1.0, 2.0]), np.array([2.0, 4.0]), np.array([0, 1]))
        '0.50 [0.50, 0.50]'
    """
    result = paired_ratio(first, second, clusters)
    return f"{result.ratio:.2f} [{result.low:.2f}, {result.high:.2f}]"


def paired_error_summary(
    rows: dict[str, NDArray[np.float64]], reference: str, clusters: NDArray[Any], metric: str, unit: str
) -> list[dict[str, str | float]]:
    """Summarize each method's geometric mean and paired ratio to a reference, with the unit in every column name.

    Args:
        rows: Errors of every problem, keyed by row name.
        reference: The row every other row is compared with.
        clusters: Cluster label of every problem, for the bootstrap.
        metric: What the error measures, for the name of its column.
        unit: Unit of the error, for example ``"mm"`` or ``"degrees"``; the ratio and interval columns are unitless.

    Returns:
        One record per row with the keys ``row``, ``"<metric>, <unit>"``, ``"ratio to <reference>, unitless"``,
        ``"ci low, unitless"`` and ``"ci high, unitless"``.

    Examples:
        >>> rows = {"first": np.array([1.0, 2.0]), "reference": np.array([2.0, 4.0])}
        >>> summary = paired_error_summary(rows, "reference", np.array([0, 1]), "centre error", "mm")
        >>> list(summary[0])
        ['row', 'centre error, mm', 'ratio to reference, unitless', 'ci low, unitless', 'ci high, unitless']
        >>> round(summary[0]["ratio to reference, unitless"], 2)
        0.5
    """
    table: list[dict[str, str | float]] = []
    for name, errors in rows.items():
        result = paired_ratio(errors, rows[reference], clusters)
        table.append(
            {
                "row": name,
                f"{metric}, {unit}": geometric_mean(errors),
                f"ratio to {reference}, unitless": result.ratio,
                "ci low, unitless": result.low,
                "ci high, unitless": result.high,
            }
        )
    return table


def draw_covariance_ellipses(
    axes: Any, centres: NDArray[np.float64], covariances: NDArray[np.float64], level: float = 2.0, **style: Any
) -> None:
    """Draw one ellipse per point that marks where the true position lies under a Gaussian error model.

    Args:
        axes: Matplotlib axes to draw on.
        centres: Ellipse centres, shape ``(M, 2)``.
        covariances: Covariances of the centres, shape ``(M, 2, 2)``, in the units of the axes.
        level: Ellipse size in standard deviations; 2 encloses about 86% of a 2D Gaussian.
        **style: Passed to :class:`matplotlib.patches.Ellipse`, for example ``fill=False`` or ``edgecolor``.

    Examples:
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> figure, axes = plt.subplots()
        >>> draw_covariance_ellipses(axes, np.zeros((1, 2)), np.diag([4.0, 1.0])[None], fill=False)
        >>> ellipse = axes.patches[0]
        >>> float(ellipse.width), float(ellipse.height)
        (8.0, 4.0)
    """
    from matplotlib.patches import Ellipse

    values, vectors = np.linalg.eigh(covariances)
    sizes = 2 * level * np.sqrt(np.clip(values, 0.0, None))
    angles = np.degrees(np.arctan2(vectors[:, 1, 1], vectors[:, 0, 1]))
    for centre, size, angle in zip(centres, sizes, angles):
        axes.add_patch(Ellipse(centre, size[1], size[0], angle=angle, **style))


def plot_error_cdf(
    axes: Any,
    errors: dict[str, NDArray[np.float64]],
    rows: list[str],
    colors: list[str] | None = None,
    labels: list[str] | None = None,
) -> None:
    """Plot the cumulative distribution of the errors of each row on a logarithmic axis.

    A curve further to the left is better: more problems end with a smaller error.

    Args:
        axes: Matplotlib axes to draw on.
        errors: Errors of every problem, keyed by row name.
        rows: The rows to draw, in legend order.
        colors: One color per row; the default color cycle when omitted.
        labels: One legend label per row; the row names when omitted.

    Examples:
        >>> class Axes:
        ...     curves = 0
        ...     def step(self, *args, **kwargs): self.curves += 1
        ...     def set_xscale(self, scale): pass
        ...     def set_ylabel(self, label): pass
        >>> axes = Axes()
        >>> plot_error_cdf(axes, {"a": np.array([2.0, 1.0]), "b": np.array([3.0])}, ["a", "b"])
        >>> axes.curves
        2
    """
    for index, row in enumerate(rows):
        values = np.sort(errors[row])
        axes.step(
            values,
            np.arange(1, len(values) + 1) / len(values),
            where="post",
            label=row if labels is None else labels[index],
            color=None if colors is None else colors[index],
        )
    axes.set_xscale("log")
    axes.set_ylabel("fraction of problems")


#: What a row of a comparison takes from the model, in legend order.
ROW_KINDS: dict[str, str] = {
    "standard": "standard: no model uncertainty",
    "confidence": "RF-DETR keypoint confidence",
    "covariance": "RF-DETR keypoint covariance",
    "control": "control: RF-DETR covariance, shuffled",
}
#: The chart color of each kind of row.
ROW_COLORS: dict[str, str] = {
    "standard": "#8E8E93",
    "confidence": "#A64DFF",
    "covariance": "#4FD6BF",
    "control": "#E8A33D",
}


@dataclass(frozen=True)
class RowUses:
    """The inputs a comparison row takes from the model, one flag per input.

    Attributes:
        confidence: The keypoint's findable probability, as a RANSAC filter or as a weight.
        covariance_size: The size of the keypoint covariance (its trace).
        covariance_shape: The full 2x2 shape and orientation of the keypoint covariance.
        shuffled_covariance: The covariances shuffled among keypoints, the control.
        robust: The Student-t loss with its degrees of freedom fitted on held-out problems. Where that fit picks
            infinite degrees of freedom, the row applies no reweighting and equals its plain row.
    """

    confidence: bool = False
    covariance_size: bool = False
    covariance_shape: bool = False
    shuffled_covariance: bool = False
    robust: bool = False


_ROWS: dict[str, tuple[str, str, RowUses]] = {
    "ransac": ("standard", "standard: RANSAC", RowUses()),
    "ransac+confident": (
        "confidence",
        "RF-DETR confidence: RANSAC on confident points",
        RowUses(confidence=True),
    ),
    "unweighted": ("standard", "standard: equal weights", RowUses()),
    "confidence": ("confidence", "RF-DETR confidence", RowUses(confidence=True)),
    "isotropic": ("covariance", "RF-DETR covariance (size only)", RowUses(covariance_size=True)),
    "covariance": (
        "covariance",
        "RF-DETR covariance",
        RowUses(covariance_size=True, covariance_shape=True),
    ),
    "permuted": ("control", "control: shuffled covariance", RowUses(shuffled_covariance=True)),
}
_ROBUST = "+robust"


def row_kind(row: str) -> str:
    """Return what a row takes from the model: one of the keys of :data:`ROW_KINDS`.

    Args:
        row: A row name such as ``"covariance"`` or ``"covariance+robust"``.

    Returns:
        ``"standard"``, ``"confidence"``, ``"covariance"`` or ``"control"``.

    Examples:
        >>> row_kind("covariance+robust"), row_kind("unweighted"), row_kind("ransac+confident")
        ('covariance', 'standard', 'confidence')
    """
    return _ROWS[row.removesuffix(_ROBUST)][0]


def row_label(row: str) -> str:
    """Return the name shown for a row in tables and charts, which says what the row takes from the model.

    Args:
        row: A row name such as ``"covariance"`` or ``"covariance+robust"``.

    Returns:
        A label starting with ``standard``, ``RF-DETR`` or ``control``, with ``+ robust`` for a Student-t row.

    Examples:
        >>> row_label("covariance+robust")
        'RF-DETR covariance + robust'
        >>> row_label("unweighted")
        'standard: equal weights'
    """
    label = _ROWS[row.removesuffix(_ROBUST)][1]
    return f"{label} + robust" if row.endswith(_ROBUST) else label


def row_uses(row: str) -> RowUses:
    """Return which inputs a row takes from the model, as one boolean per input.

    Args:
        row: A row name such as ``"covariance"`` or ``"covariance+robust"``.

    Returns:
        The :class:`RowUses` flags of the row; ``robust`` is true for a ``+robust`` row.

    Examples:
        >>> row_uses("covariance+robust")
        RowUses(confidence=False, covariance_size=True, covariance_shape=True, shuffled_covariance=False, robust=True)
        >>> row_uses("ransac").robust
        False
    """
    return replace(_ROWS[row.removesuffix(_ROBUST)][2], robust=row.endswith(_ROBUST))


def row_color(row: str) -> str:
    """Return the chart color of a row, shared by every row of the same kind.

    Args:
        row: A row name such as ``"covariance"`` or ``"covariance+robust"``.

    Returns:
        A hex color from :data:`ROW_COLORS`.

    Examples:
        >>> row_color("covariance+robust") == row_color("covariance") != row_color("unweighted")
        True
    """
    return ROW_COLORS[row_kind(row)]


def kind_legend(axes: Any) -> None:
    """Add a legend that names each color of :data:`ROW_COLORS` by what the rows take from the model.

    Args:
        axes: Matplotlib axes to add the legend to.

    Examples:
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> figure, axes = plt.subplots()
        >>> kind_legend(axes)
        >>> len(axes.get_legend().get_texts())
        4
    """
    from matplotlib.patches import Patch

    axes.legend(handles=[Patch(color=ROW_COLORS[kind], label=label) for kind, label in ROW_KINDS.items()])
