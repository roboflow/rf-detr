# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Estimate camera pose from 2D keypoints of people whose 3D joints are known.

Purpose: Compare the pose accuracy of different per-keypoint covariance weightings. Scope: Each perspective-n-point
problem is solved independently. Covariance permutation spans all problems. Usage: Pass a list of Problem records and
the reference Camera to pose_ladder. Use fit_nu on held-out problems. Outputs: World-to-camera poses or arrays of
angular and camera-centre errors for each weighting. Failure: OpenCV is required for RANSAC and undistortion. Weighted
fitting requires positive-definite precision blocks     for the observations used in the fit. Used by: The camera-pose
cookbook and the rig initializer, which uses the RANSAC pose.

Every weighted fit starts from the same OpenCV RANSAC pose and minimizes Mahalanobis reprojection error in normalized
camera coordinates. The robust rows reweight that error under a Student-t model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

from rfdetr._multiview.common import (
    ERROR_FLOOR,
    WEIGHTINGS,
    Camera,
    normalized_precision,
    pixel_covariance,
    rotation_error,
    student_t_weight,
)

__doctest_requires__ = {("ransac", "fit_nu", "pose_ladder"): ["cv2"]}

#: Fewest keypoints of a problem (EPnP needs four; two more keep near-degenerate sets out).
MIN_POINTS: int = 6
#: Inlier threshold (px) of OpenCV's RANSAC PnP, the baseline row and the start of every other row.
RANSAC_PX: float = 8.0
#: Student-t degrees of freedom the robust rows are fitted over (``inf``: no reweighting).
NUS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, float("inf"))


@dataclass(frozen=True)
class Problem:
    """Hold the observations for one perspective-n-point fit.

    Attributes:
        points: Known 3D joints, shape ``(m, 3)``.
        pixels: Predicted 2D keypoints, shape ``(m, 2)``.
        covariance: Rescaled pixel covariances, shape ``(m, 2, 2)``.
        confidence: Per-keypoint findable probability, shape ``(m,)``.
        area: Box area of each keypoint's person, in any positive unit, shape ``(m,)``.
        joint: Joint index of each keypoint, shape ``(m,)``.
        frame: First annotated frame of the window, even when that frame has no detection.
    """

    points: NDArray[np.float64]
    pixels: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confidence: NDArray[np.float64]
    area: NDArray[np.float64]
    joint: NDArray[np.int64]
    frame: int


def _reprojection(
    points: NDArray[np.float64],
    normalized: NDArray[np.float64],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the residual between projected and observed normalized coordinates."""
    camera_points = points @ rotation.T + translation
    depth = camera_points[:, 2:3]
    safe_depth: NDArray[np.float64] = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    return np.asarray(camera_points[:, :2] / safe_depth - normalized)


def solve(
    points: NDArray[np.float64],
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Minimize the Mahalanobis reprojection error of one problem by Levenberg-Marquardt.

    Args:
        points: Known 3D joints, shape ``(m, 3)`` with ``m`` at least 3. Zero-weight rows count toward ``m``, but the
            pose is determined only by at least three points with nonzero precision.
        normalized: Observations in undistorted normalized coordinates, shape ``(m, 2)``.
        precision: Inverse covariances in the same coordinates, shape ``(m, 2, 2)``. Zero blocks have no weight.
        rotation: Starting rotation, shape ``(3, 3)``.
        translation: Starting translation, shape ``(3,)``.

    Returns:
        The fitted rotation and translation, or the starting pose if the fit fails to improve a valid pose or places
        a used point behind the camera.

    Raises:
        ValueError: From SciPy, if ``points`` has fewer than three rows while at least one has nonzero precision:
            Levenberg-Marquardt needs as many residuals, two per row, as the six pose parameters.

    Examples:
        >>> points = np.random.default_rng(0).normal(size=(8, 3))
        >>> translation = np.array([0.0, 0.0, 6.0])
        >>> camera_points = points + translation
        >>> normalized = camera_points[:, :2] / camera_points[:, 2:3]
        >>> precision = np.broadcast_to(np.eye(2), (len(points), 2, 2))
        >>> fitted = solve(points, normalized, precision, np.eye(3), translation + 0.1)
        >>> bool(np.abs(fitted[1] - translation).max() < 1e-6)
        True
    """
    used = np.any(precision, axis=(1, 2))
    if not used.any():
        return rotation, translation

    used_points, used_normalized = points[used], normalized[used]
    # The transpose of the lower Cholesky factor gives a residual with squared norm equal to Mahalanobis distance.
    root_transpose = np.linalg.cholesky(precision[used]).swapaxes(-1, -2)
    initial = np.concatenate([Rotation.from_matrix(rotation).as_rotvec(), translation])

    def residual(parameters: NDArray[np.float64]) -> NDArray[np.float64]:
        """Whiten the reprojection error and keep zero-weight observations at zero."""
        fitting_rotation = Rotation.from_rotvec(parameters[:3]).as_matrix()
        difference = _reprojection(used_points, used_normalized, fitting_rotation, parameters[3:])
        whitened = np.zeros(normalized.shape, dtype=np.float64)
        whitened[used] = (root_transpose @ difference[..., None])[..., 0]
        return whitened.ravel()

    initial_difference = _reprojection(used_points, used_normalized, rotation, translation)
    initial_residual = (root_transpose @ initial_difference[..., None]).ravel()
    result = least_squares(residual, initial, method="lm", x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    fitted_rotation = Rotation.from_rotvec(result.x[:3]).as_matrix()
    fitted_translation = result.x[3:]
    if not np.all(used_points @ fitted_rotation[2] + fitted_translation[2] > 0):
        return rotation, translation
    if np.all(used_points @ rotation[2] + translation[2] > 0) and result.cost >= 0.5 * (
        initial_residual @ initial_residual
    ):
        return rotation, translation
    return fitted_rotation, fitted_translation


def robust(
    points: NDArray[np.float64],
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    rotation: NDArray[np.float64],
    translation: NDArray[np.float64],
    nu: float,
    iterations: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit the pose under a Student-t reprojection model by iteratively reweighting the observations.

    Args:
        points: Known 3D joints, shape ``(m, 3)``.
        normalized: Observations in undistorted normalized coordinates, shape ``(m, 2)``.
        precision: Inverse covariances, shape ``(m, 2, 2)``. Zero blocks have no weight.
        rotation: Starting rotation, shape ``(3, 3)``.
        translation: Starting translation, shape ``(3,)``.
        nu: Student-t degrees of freedom. Infinity keeps the starting pose.
        iterations: Reweighting rounds.

    Returns:
        The fitted rotation and translation.

    Examples:
        >>> rotation, translation = np.eye(3), np.array([0.0, 0.0, 6.0])
        >>> fitted = robust(np.empty((0, 3)), np.empty((0, 2)), np.empty((0, 2, 2)), rotation, translation, np.inf)
        >>> fitted[0] is rotation
        True
    """
    if nu == np.inf:
        return rotation, translation

    used = np.any(precision, axis=(1, 2))
    used_points, used_normalized, used_precision = points[used], normalized[used], precision[used]
    weight = np.ones(len(points))
    for _ in range(iterations):
        difference = _reprojection(used_points, used_normalized, rotation, translation)
        distance = np.einsum("ni,nij,nj->n", difference, used_precision, difference)
        weight[used] = student_t_weight(distance, nu)
        rotation, translation = solve(points, normalized, precision * weight[:, None, None], rotation, translation)
    return rotation, translation


def ransac(
    points: NDArray[np.float64], pixels: NDArray[np.float64], camera: Camera, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fit one camera pose with OpenCV's RANSAC and refine it on the inliers.

    EPnP fits minimal sets, then Levenberg-Marquardt refines the consensus. A problem with fewer than four inliers
    falls back to EPnP on all its points.

    Args:
        points: Known 3D joints, shape ``(m, 3)``.
        pixels: Predicted keypoints, shape ``(m, 2)``.
        camera: Camera whose intrinsics and distortion OpenCV uses.
        seed: Seed for the OpenCV random generator.

    Returns:
        The rotation and translation with shapes ``(3, 3)`` and ``(3,)``.

    Examples:
        >>> camera = Camera(np.diag([500.0, 500.0, 1.0]), np.zeros(5), np.eye(3), np.array([0.0, 0.0, 5.0]))
        >>> points = np.random.default_rng(0).normal(size=(12, 3))
        >>> rotation, translation = ransac(points, camera.project(points), camera)
        >>> bool(np.abs(translation - camera.translation).max() < 1e-3)
        True
    """
    import cv2

    cv2.setRNGSeed(seed)
    found, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        points,
        pixels,
        camera.intrinsics,
        camera.distortion,
        iterationsCount=200,
        reprojectionError=RANSAC_PX,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if found and inliers is not None and len(inliers) >= 4:
        # OpenCV returns int32 row indices, but its stubs type every array as integer or floating.
        rows = cast("NDArray[np.int32]", inliers[:, 0])
        rotation_vector, translation = cv2.solvePnPRefineLM(
            points[rows], pixels[rows], camera.intrinsics, camera.distortion, rotation_vector, translation
        )
    else:
        _, rotation_vector, translation = cv2.solvePnP(
            points, pixels, camera.intrinsics, camera.distortion, flags=cv2.SOLVEPNP_EPNP
        )
    return np.asarray(cv2.Rodrigues(rotation_vector)[0], dtype=np.float64), np.asarray(
        translation, dtype=np.float64
    ).reshape(3)


def pose_errors(
    rotations: NDArray[np.float64], translations: NDArray[np.float64], camera: Camera
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Measure rotation and camera-centre errors against a reference camera.

    Args:
        rotations: Estimated rotations, shape ``(S, 3, 3)``.
        translations: Estimated translations, shape ``(S, 3)``.
        camera: The reference camera.

    Returns:
        Rotation errors in degrees and centre errors in world units, each of shape ``(S,)``.

    Examples:
        >>> camera = Camera(np.eye(3), np.zeros(5), np.eye(3), np.array([0.0, 0.0, 2.0]))
        >>> [error.tolist() for error in pose_errors(np.eye(3)[None], np.array([[0.0, 0.0, 3.0]]), camera)]
        [[0.0], [1.0]]
    """
    centres = -(rotations.swapaxes(-1, -2) @ translations[..., None])[..., 0]
    return rotation_error(rotations, camera.rotation), np.linalg.norm(centres - camera.centre, axis=-1)


def _precision(
    problems: list[Problem], camera: Camera, normalized: list[NDArray[np.float64]], weighting: str, seed: int
) -> list[NDArray[np.float64]]:
    """Build normalized precisions and let the permutation pool span all problems."""
    covariance = pixel_covariance(
        weighting,
        np.concatenate([problem.covariance for problem in problems]),
        np.concatenate([problem.confidence for problem in problems]),
        np.concatenate([problem.area for problem in problems]),
        np.concatenate([problem.joint for problem in problems]),
        seed,
    )
    precision = normalized_precision(covariance, np.concatenate(normalized), camera)
    boundaries = np.cumsum([len(problem.points) for problem in problems[:-1]], dtype=np.intp)
    return np.split(precision, boundaries)


def fit_nu(
    problems: list[Problem], camera: Camera, weighting: str, nus: tuple[float, ...] = NUS, seed: int = 0
) -> float:
    """Pick the Student-t degrees of freedom of one weighting by held-out camera-centre error.

    Args:
        problems: Problems held out from the evaluation.
        camera: The reference camera.
        weighting: One of :data:`WEIGHTINGS`.
        nus: Candidate degrees of freedom.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        The candidate with the lowest mean log10 camera-centre error.

    Examples:
        >>> camera = Camera(np.diag([500.0, 500.0, 1.0]), np.zeros(5), np.eye(3), np.array([0.0, 0.0, 5.0]))
        >>> points = np.random.default_rng(0).normal(size=(12, 3))
        >>> covariance = np.broadcast_to(np.eye(2), (len(points), 2, 2))
        >>> problem = Problem(points, camera.project(points), covariance, np.ones(12), np.ones(12), np.arange(12), 0)
        >>> fit_nu([problem], camera, "unweighted", nus=(2.0,))
        2.0
    """
    normalized = [camera.undistort(problem.pixels) for problem in problems]
    precisions = _precision(problems, camera, normalized, weighting, seed)
    inputs = list(zip((problem.points for problem in problems), normalized, precisions))
    base = [
        solve(*data, *ransac(problem.points, problem.pixels, camera, seed=index))
        for index, (problem, data) in enumerate(zip(problems, inputs))
    ]

    def score(nu: float) -> float:
        """Score one candidate by the mean clipped log camera-centre error."""
        poses = [robust(*data, *pose, nu) for data, pose in zip(inputs, base)]
        rotations, translations = zip(*poses)
        _, centres = pose_errors(np.stack(rotations), np.stack(translations), camera)
        return float(np.mean(np.log10(np.clip(centres, ERROR_FLOOR, None))))

    return min(tqdm(nus, desc=f"fit nu, {weighting}", leave=False), key=score)


def pose_ladder(
    problems: list[Problem], camera: Camera, nus: dict[str, float] | None = None, confident: float = 0.5, seed: int = 0
) -> dict[str, dict[str, NDArray[np.float64]]]:
    """Solve every problem with every row of the ladder and return the errors.

    The rows are plain RANSAC, RANSAC on confident keypoints, every covariance weighting and the requested robust fits.
    All weighted fits start from plain RANSAC.

    Args:
        problems: The problems of one camera.
        camera: The reference camera, for intrinsics and for the errors.
        nus: Student-t degrees of freedom per weighting, fitted on held-out problems with :func:`fit_nu`.
        confident: Findable-probability cut of the ``ransac+confident`` row.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        Rotation errors in degrees and centre errors in world units, keyed by weighting row.

    Examples:
        >>> camera = Camera(np.diag([500.0, 500.0, 1.0]), np.zeros(5), np.eye(3), np.array([0.0, 0.0, 5.0]))
        >>> points = np.random.default_rng(0).normal(size=(12, 3))
        >>> covariance = np.broadcast_to(np.eye(2), (len(points), 2, 2))
        >>> problem = Problem(points, camera.project(points), covariance, np.ones(12), np.ones(12), np.arange(12), 0)
        >>> pose_ladder([problem], camera)["centre"]["covariance"].round(6).tolist()
        [0.0]
    """
    normalized = [camera.undistort(problem.pixels) for problem in problems]
    start = [ransac(problem.points, problem.pixels, camera, seed=index) for index, problem in enumerate(problems)]
    confident_start = []
    for index, problem in enumerate(problems):
        keep = problem.confidence >= confident
        if keep.sum() < MIN_POINTS:
            confident_start.append(start[index])
        else:
            confident_start.append(ransac(problem.points[keep], problem.pixels[keep], camera, seed=index))

    poses = {"ransac": start, "ransac+confident": confident_start}
    for weighting in tqdm(WEIGHTINGS, desc="pose ladder", leave=False):
        precisions = _precision(problems, camera, normalized, weighting, seed)
        inputs = list(zip((problem.points for problem in problems), normalized, precisions))
        fitted = [solve(*data, *pose) for data, pose in zip(inputs, start)]
        poses[weighting] = fitted
        if nus is not None and weighting in nus:
            poses[f"{weighting}+robust"] = [robust(*data, *pose, nus[weighting]) for data, pose in zip(inputs, fitted)]

    angles, centres = {}, {}
    for name, row in poses.items():
        rotations, translations = zip(*row)
        angles[name], centres[name] = pose_errors(np.stack(rotations), np.stack(translations), camera)
    return {"rotation": angles, "centre": centres}
