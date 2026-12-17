# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Reconstruct camera rigs and 3D joints from corresponding 2D keypoints.

Purpose: Compare how pixel covariance weightings affect rig self-calibration with known intrinsics. Scope: OpenCV
initializes the rig from views 0 and 1 and fits the other views with PnP. SciPy refines the cameras and     joints by
minimizing Mahalanobis reprojection error, keeping camera 0 fixed and camera 1's translation unit length. Usage: Build
Observations, group them with window_rows, and call rig_ladder or fit_nu on the selected windows. Outputs: Reconstructed
extrinsics and joints, with errors scored after similarity alignment to the calibration. Failure: Untriangulable joints
are NaN. Initialization requires enough positive-depth baseline correspondences,     and rig scoring requires non-
collinear camera centres. Used by: The rig self-calibration cookbook and the Panoptic observation builder.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation
from tqdm.auto import tqdm

from rfdetr._multiview import pnp
from rfdetr._multiview.common import (
    WEIGHTINGS,
    Camera,
    normalized_precision,
    pixel_covariance,
    rotation_error,
    student_t_weight,
)

__doctest_requires__ = {("essential_pose", "incremental_init", "undistort_views"): ["cv2"]}

#: Fewest correspondences of views 0 and 1 in a problem, the least the five-point solver needs with margin.
MIN_PAIR_POINTS: int = 8
#: Metrics of every problem: degrees (rotation), world units (camera centre, joint error) and percent (scale).
METRICS: tuple[str, ...] = ("rotation", "centre", "scale", "mpjpe")


@dataclass(frozen=True)
class Observations:
    """Correspondences of a rig: ``N`` (person, joint) rows seen by up to ``V`` views.

    Attributes:
        xy: Predicted keypoints in distorted pixels, shape ``(N, V, 2)``; zero where the view did not see the row.
        covariance: Rescaled pixel covariances, shape ``(N, V, 2, 2)``.
        confidence: Per-keypoint findable probability, shape ``(N, V)``.
        area: Box area of the person in each view, shape ``(N, V)``.
        mask: Whether each view saw the row, shape ``(N, V)``.
        joint: Joint index of each row, shape ``(N,)``.
        points: Ground-truth 3D joint of each row, shape ``(N, 3)``; used only to score, never to solve.
        frame: Annotated frame of each row, shape ``(N,)``.
    """

    xy: NDArray[np.float64]
    covariance: NDArray[np.float64]
    confidence: NDArray[np.float64]
    area: NDArray[np.float64]
    mask: NDArray[np.bool_]
    joint: NDArray[np.int64]
    points: NDArray[np.float64]
    frame: NDArray[np.int64]

    def __len__(self) -> int:
        """Return the number of correspondence rows."""
        return len(self.frame)


def similarity_align(
    source: NDArray[np.float64], target: NDArray[np.float64]
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Return the least-squares similarity ``target ~ scale * source @ rotation.T + translation`` (Umeyama, 1991).

    Args:
        source: Points, shape ``(N, 3)``.
        target: Corresponding points, shape ``(N, 3)``.

    Returns:
        ``(scale, rotation, translation)``: scale, a proper rotation ``(3, 3)`` and a translation ``(3,)``.

    Examples:
        >>> source = np.random.default_rng(0).normal(size=(6, 3))
        >>> scale, alignment_rotation, translation = similarity_align(source, 2.0 * source + 1.0)
        >>> round(scale, 6), bool(np.allclose(translation, 1.0))
        (2.0, True)
    """
    mean_source, mean_target = source.mean(0), target.mean(0)
    centered_source, centered_target = source - mean_source, target - mean_target
    left_vectors, singular_values, right_vectors = np.linalg.svd(
        centered_target.T @ centered_source / len(centered_source)
    )
    sign = np.ones(3)
    sign[2] = np.sign(np.linalg.det(left_vectors) * np.linalg.det(right_vectors)) or 1.0
    alignment_rotation = (left_vectors * sign) @ right_vectors
    alignment_scale = float((singular_values * sign).sum() / ((centered_source**2).sum() / len(centered_source)))
    return alignment_scale, alignment_rotation, mean_target - alignment_scale * alignment_rotation @ mean_source


def _reprojection(
    points: NDArray[np.float64], normalized: NDArray[np.float64], extrinsics: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the projected-minus-observed normalized coordinates of each point in each view."""
    camera_points = np.einsum("vij,nj->nvi", extrinsics[:, :, :3], points) + extrinsics[:, :, 3]
    depth = camera_points[..., 2:3]
    safe_depth: NDArray[np.float64] = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    return np.asarray(camera_points[..., :2] / safe_depth - normalized)


def _refine_point(
    start: NDArray[np.float64],
    measurements: NDArray[np.float64],
    precision: NDArray[np.float64],
    views: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Refine one point by least squares on its whitened reprojection error in the given views."""
    root_transpose = np.linalg.cholesky(precision).swapaxes(-1, -2)

    def residual(point: NDArray[np.float64]) -> NDArray[np.float64]:
        """Whiten the reprojection error of the views that observe this point."""
        difference = _reprojection(point[None], measurements[None], views)[0]
        return np.asarray(root_transpose @ difference[..., None]).ravel()

    return np.asarray(least_squares(residual, start, method="lm").x)


def triangulate(
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    extrinsics: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Triangulate points by conditioned DLT and refine each by weighted least squares.

    A used view that has the refined point behind it cannot have seen the point. When at least two used views keep
    it in front, the point is refined once more from those views alone.

    Args:
        normalized: Undistorted normalized observations, shape ``(N, V, 2)``.
        precision: Inverse covariances in the same coordinates, shape ``(N, V, 2, 2)``; zero marks an unused view.
        extrinsics: Camera ``[rotation | translation]`` matrices, shape ``(V, 3, 4)``.

    Returns:
        Points, shape ``(N, 3)``; NaN for a point seen by fewer than two used views, or when neither its refined point
        nor its DLT start lies in front of every view kept.

    Examples:
        >>> extrinsics = np.stack((np.eye(3, 4), np.eye(3, 4)))
        >>> extrinsics[1, 0, 3] = 1.0
        >>> precision = np.broadcast_to(np.eye(2), (1, 2, 2, 2))
        >>> point = triangulate(np.array([[[0., 0.], [0.2, 0.]]]), precision, extrinsics)
        >>> bool(np.allclose(point, [[0., 0., 5.]]))
        True
    """
    used = np.any(precision, axis=(-1, -2))
    active = np.flatnonzero(used.sum(1) >= 2)
    points = np.full((len(normalized), 3), np.nan)
    if not active.size:
        return points

    # Scaling the world coordinates by the average camera translation balances the DLT columns.
    scale = np.linalg.norm(extrinsics[:, :, 3], axis=1).mean()
    conditioned = _extrinsics(extrinsics[:, :, :3] * scale, extrinsics[:, :, 3])
    rows = normalized[active, ..., None] * conditioned[:, 2:3] - conditioned[:, :2]
    rows = np.where(used[active, ..., None, None], rows, 0.0).reshape(len(active), -1, 4)
    homogeneous = np.linalg.svd(rows, full_matrices=False)[2][:, -1]
    divisor = homogeneous[:, 3:]
    starts = scale * homogeneous[:, :3] / np.where(np.abs(divisor) > 1e-12, divisor, 1e-12)
    for index, start in zip(active, starts):
        seen = np.flatnonzero(used[index])
        fitted = _refine_point(start, normalized[index, seen], precision[index, seen], extrinsics[seen])
        ahead = extrinsics[seen, 2, :3] @ fitted + extrinsics[seen, 2, 3] > 0
        if not ahead.all() and ahead.sum() >= 2:
            # Drop the views that have the point behind them and refit once from the views in front.
            seen = seen[ahead]
            fitted = _refine_point(start, normalized[index, seen], precision[index, seen], extrinsics[seen])
        depth_rows = extrinsics[seen, 2, :3]
        depth_offsets = extrinsics[seen, 2, 3]
        if np.all(depth_rows @ fitted + depth_offsets > 0):
            points[index] = fitted
        elif np.all(depth_rows @ start + depth_offsets > 0):
            points[index] = start
    return points


def mahalanobis(
    points: NDArray[np.float64],
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    extrinsics: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the squared Mahalanobis reprojection distance of every point in every view.

    Args:
        points: Reconstructed points, shape ``(N, 3)``.
        normalized: Undistorted observations, shape ``(N, V, 2)``.
        precision: Inverse covariances, shape ``(N, V, 2, 2)``.
        extrinsics: Camera rotation and translation blocks, shape ``(V, 3, 4)``.

    Returns:
        Squared distances, shape ``(N, V)``.

    Examples:
        >>> mahalanobis(np.array([[0., 0., 1.]]), np.array([[[1., 2.]]]),
        ...             np.eye(2)[None, None], np.eye(3, 4)[None]).tolist()
        [[5.0]]
    """
    residual = _reprojection(points, normalized, extrinsics)
    return np.asarray(np.einsum("nvi,nvij,nvj->nv", residual, precision, residual), dtype=np.float64)


def undistort_views(obs: Observations, cameras: list[Camera]) -> NDArray[np.float64]:
    """Map each view's visible keypoints to undistorted normalized coordinates.

    Args:
        obs: The correspondences in pixels.
        cameras: Cameras defining the intrinsics and distortion of each view.

    Returns:
        Normalized keypoints, shape ``(N, V, 2)``, with zeros for unseen views.

    Examples:
        >>> camera = Camera(np.diag([100., 100., 1.]), np.zeros(5), np.eye(3), np.zeros(3))
        >>> obs = Observations(np.array([[[10., 20.]]]), np.eye(2)[None, None], np.ones((1, 1)),
        ...                    np.ones((1, 1)), np.ones((1, 1), dtype=bool), np.zeros(1, dtype=int),
        ...                    np.zeros((1, 3)), np.zeros(1, dtype=int))
        >>> undistort_views(obs, [camera]).tolist()
        [[[0.1, 0.2]]]
    """
    normalized = np.zeros_like(obs.xy)
    for view, camera in enumerate(cameras):
        seen = obs.mask[:, view]
        normalized[seen, view] = camera.undistort(obs.xy[seen, view])
    return normalized


def view_precisions(
    obs: Observations, normalized: NDArray[np.float64], cameras: list[Camera], weighting: str, seed: int = 0
) -> NDArray[np.float64]:
    """Return the normalized-coordinate precision of every observation under one weighting, shape ``(N, V, 2, 2)``.

    Args:
        obs: The correspondences.
        normalized: Output of :func:`undistort_views`.
        cameras: Cameras whose intrinsics move the pixel covariances to normalized coordinates.
        weighting: One of :data:`rfdetr._multiview.common.WEIGHTINGS`.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        Precisions, zero where the view did not see the row.

    Examples:
        >>> camera = Camera(np.eye(3), np.zeros(5), np.eye(3), np.zeros(3))
        >>> obs = Observations(np.zeros((1, 1, 2)), np.eye(2)[None, None], np.ones((1, 1)),
        ...                    np.ones((1, 1)), np.ones((1, 1), dtype=bool), np.zeros(1, dtype=int),
        ...                    np.zeros((1, 3)), np.zeros(1, dtype=int))
        >>> view_precisions(obs, obs.xy, [camera], "unweighted")[0, 0].tolist()
        [[0.8, 0.0], [0.0, 0.8]]
    """
    out = np.zeros(obs.mask.shape + (2, 2))
    for view, camera in enumerate(cameras):
        seen = obs.mask[:, view]
        cov = pixel_covariance(
            weighting,
            obs.covariance[seen, view],
            obs.confidence[seen, view],
            obs.area[seen, view],
            obs.joint[seen],
            seed,
        )
        out[seen, view] = normalized_precision(cov, normalized[seen, view], camera)
    return out


def essential_pose(
    first_points: NDArray[np.float64], second_points: NDArray[np.float64], threshold: float, seed: int = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Estimate the relative pose with OpenCV's five-point RANSAC and a least-median-of-squares fallback.

    Args:
        first_points: Undistorted normalized points of the first view, shape ``(n, 2)``.
        second_points: The same points in the second view, shape ``(n, 2)``.
        threshold: RANSAC inlier distance in normalized units.
        seed: Seed of OpenCV's random generator.

    Returns:
        ``(rotation, translation, inliers)`` with ``second_points ~ rotation @ first_points + translation``, a
        unit-length ``translation`` and a boolean inlier mask ``(n,)``.

    Raises:
        ValueError: If OpenCV finds no essential matrix.

    Examples:
        >>> points = np.random.default_rng(3).uniform([-1., -1., 3.], [1., 1., 6.], size=(24, 3))
        >>> first = points[:, :2] / points[:, 2:]
        >>> second = (points[:, :2] + [1., 0.]) / points[:, 2:]
        >>> rotation, translation, inliers = essential_pose(first, second, 1e-4)
        >>> bool(np.allclose(translation, [1., 0., 0.], atol=1e-5) and inliers.all())
        True
    """
    import cv2

    first_array, second_array = (
        np.ascontiguousarray(first_points, np.float64),
        np.ascontiguousarray(second_points, np.float64),
    )
    cv2.setRNGSeed(seed)
    essential, mask = cv2.findEssentialMat(
        first_array, second_array, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=float(threshold)
    )
    if essential is None or mask is None or mask.sum() < 5:
        essential, mask = cv2.findEssentialMat(first_array, second_array, np.eye(3), method=cv2.LMEDS, prob=0.999)
    if essential is None or essential.shape[0] < 3:
        raise ValueError("OpenCV found no essential matrix for the correspondences")
    _, rotation, translation, mask = cv2.recoverPose(essential[:3], first_array, second_array, np.eye(3), mask=mask)
    return (
        np.asarray(rotation, np.float64),
        np.asarray(translation, np.float64).reshape(3) / np.linalg.norm(translation),
        mask.reshape(-1) > 0,
    )


def _extrinsics(rotations: NDArray[np.float64], translations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Join camera rotation matrices and translation columns."""
    return np.concatenate([rotations, translations[..., None]], -1)


def incremental_init(
    normalized: NDArray[np.float64],
    pixels: NDArray[np.float64],
    mask: NDArray[np.bool_],
    cameras: list[Camera],
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Build the unweighted starting rig and points shared by every bundle adjustment.

    Initialize views 0 and 1 from the essential matrix. Register the other views by PnP on triangulated inliers,
    falling back to all positive-depth baseline points when needed. Finally triangulate across all registered views.

    Args:
        normalized: Undistorted normalized observations, shape ``(M, V, 2)``.
        pixels: Distorted pixel observations, shape ``(M, V, 2)``.
        mask: Which views saw each row, shape ``(M, V)``.
        cameras: Cameras whose intrinsics are used.
        seed: Seed of OpenCV's random generator.

    Returns:
        ``(rotations, translations, points, used)`` of shapes ``(V, 3, 3)``, ``(V, 3)``, ``(M, 3)`` and ``(M, V)``.
        The mask ``used`` drops observations whose start point lies behind the camera.

    Examples:
        >>> camera = Camera(np.diag([500., 500., 1.]), np.zeros(5), np.eye(3), np.zeros(3))
        >>> points = np.random.default_rng(3).uniform([-1., -1., 3.], [1., 1., 6.], size=(24, 3))
        >>> views = np.stack((points, points + [1., 0., 0.]), axis=1)
        >>> normalized = views[..., :2] / views[..., 2:]
        >>> used = np.ones(normalized.shape[:2], dtype=bool)
        >>> _, _, estimate, used = incremental_init(normalized, 500. * normalized, used, [camera, camera])
        >>> # The start is only as accurate as OpenCV's RANSAC threshold allows; bundle adjustment refines it.
        >>> bool(used.all() and np.allclose(estimate, points, atol=0.2))
        True
    """
    views = mask.shape[1]
    unit = np.zeros(mask.shape + (2, 2))
    for view in range(views):
        seen = mask[:, view]
        unit[seen, view] = normalized_precision(np.eye(2), normalized[seen, view], cameras[view])
    pair = mask[:, 0] & mask[:, 1]
    rows = np.flatnonzero(pair)
    focal = float(np.mean([np.diag(camera.intrinsics)[:2] for camera in cameras[:2]]))
    pair_rotation, pair_translation, inliers = essential_pose(
        normalized[rows, 0], normalized[rows, 1], pnp.RANSAC_PX / focal, seed
    )
    rotations, translations = np.tile(np.eye(3), (views, 1, 1)), np.zeros((views, 3))
    rotations[1], translations[1] = pair_rotation, pair_translation
    first = triangulate(normalized[:, :2], unit[:, :2], _extrinsics(rotations[:2], translations[:2]))
    inlier = np.zeros(len(mask), bool)
    inlier[rows[inliers]] = True
    # The fallback may use essential-matrix outliers, but must keep positive depth in both baseline cameras.
    baseline_depth = first @ rotations[:2, 2].T + translations[:2, 2]
    supported = pair & np.isfinite(first).all(1) & (baseline_depth > 0).all(1)
    for view in range(2, views):
        seen = inlier & supported & mask[:, view]
        if seen.sum() < pnp.MIN_POINTS:
            seen = supported & mask[:, view]
        if seen.sum() < pnp.MIN_POINTS:
            raise ValueError(f"Camera {view} has too few positive-depth baseline points for PnP.")
        rotations[view], translations[view] = pnp.ransac(first[seen], pixels[seen, view], cameras[view])
    points = triangulate(normalized, unit, _extrinsics(rotations, translations))
    depth = np.einsum("vj,mj->mv", rotations[:, 2], points) + translations[:, 2]
    return rotations, translations, points, mask & (depth > 0)


def bundle_adjust(
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    rotations: NDArray[np.float64],
    translations: NDArray[np.float64],
    points: NDArray[np.float64],
    iterations: int = 50,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Refine cameras and points by sparse least squares on the Mahalanobis reprojection error.

    Camera 0 stays fixed and camera 1's translation keeps unit length to fix the scale. A point that the fit places
    behind a camera observing it has a wrong observation, which need not be the one behind: when observations behind
    their cameras are fewer than half of the used ones, the problem is refitted once without any observation of those
    points, and if that leaves no observation, the starting cameras are returned with every point NaN. When they are at
    least half, the fit is taken for a mirrored rig, which reproduces the same pixels, and the starting geometry is
    returned instead.

    Args:
        normalized: Undistorted normalized observations, shape ``(M, V, 2)``.
        precision: Inverse covariances in the same coordinates, shape ``(M, V, 2, 2)``; zero marks an unused view.
        rotations: Start rotations, shape ``(V, 3, 3)``.
        translations: Start translations, shape ``(V, 3)``.
        points: Start points, shape ``(M, 3)``.
        iterations: Maximum number of residual evaluations in the trust-region fit.

    Returns:
        ``(rotations, translations, points)`` with NaN for points with fewer than two used views, with a nonpositive
        depth, or left out of the refit.

    Examples:
        >>> rotations = np.broadcast_to(np.eye(3), (2, 3, 3))
        >>> translations = np.array([[0., 0., 0.], [2., 0., 0.]])
        >>> precision = np.broadcast_to(np.eye(2), (1, 2, 2, 2))
        >>> bundle_adjust(np.array([[[0., 0.], [0.2, 0.]]]), precision,
        ...               rotations, translations, np.array([[0., 0., 5.]]))[1].tolist()
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    """
    used = np.any(precision, axis=(-1, -2))
    active = used.sum(1) >= 2
    fitted_points = np.full_like(points, np.nan)
    if not active.any():
        return rotations.copy(), translations.copy(), fitted_points

    used = used[active]
    measurements = np.where(used[..., None], normalized[active], 0.0)
    # Zero-precision blocks are singular. Give them a factor to whiten with and zero their residuals below.
    blocks = np.where(used[..., None, None], precision[active], np.eye(2))
    root_transpose = np.linalg.cholesky(blocks).swapaxes(-1, -2)
    camera_start = np.column_stack((Rotation.from_matrix(rotations[1:]).as_rotvec(), translations[1:])).ravel()
    point_start = np.where(np.isfinite(points[active]), points[active], 0.0).ravel()
    initial = np.concatenate((camera_start, point_start))
    camera_size = camera_start.size

    # Each used view contributes two adjacent residuals, both depending on the point and on its camera if free.
    point_index, view_index = np.nonzero(used)
    view_count = used.shape[1]
    rows = 2 * (point_index * view_count + view_index)[:, None] + np.arange(2)
    sparsity = lil_matrix((2 * used.size, initial.size), dtype=bool)
    point_columns = camera_size + 3 * np.repeat(point_index, 2)
    sparsity[rows.ravel()[:, None], point_columns[:, None] + np.arange(3)] = True
    moving = view_index > 0
    camera_columns = 6 * np.repeat(view_index[moving] - 1, 2)
    sparsity[rows[moving].ravel()[:, None], camera_columns[:, None] + np.arange(6)] = True

    def unpack(
        parameters: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Decode the free cameras and enforce the baseline gauge without changing camera zero."""
        moving_cameras = parameters[:camera_size].reshape(-1, 6)
        new_rotations, new_translations = rotations.copy(), translations.copy()
        new_rotations[1:] = Rotation.from_rotvec(moving_cameras[:, :3]).as_matrix()
        new_translations[1:] = moving_cameras[:, 3:]
        new_translations[1] /= np.linalg.norm(new_translations[1])
        return new_rotations, new_translations, parameters[camera_size:].reshape(-1, 3)

    def residual(parameters: NDArray[np.float64], counted: NDArray[np.bool_]) -> NDArray[np.float64]:
        """Return the whitened reprojection errors with zero contribution from the observations not ``counted``."""
        new_rotations, new_translations, new_points = unpack(parameters)
        difference = _reprojection(new_points, measurements, _extrinsics(new_rotations, new_translations))
        whitened = (root_transpose @ difference[..., None])[..., 0]
        return np.asarray(whitened * counted[..., None]).ravel()

    def solve(
        counted: NDArray[np.bool_],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Fit the ``counted`` observations from the start and return the cameras, the points and every depth."""
        result = least_squares(
            residual,
            initial,
            method="trf",
            jac_sparsity=sparsity.tocsr(),
            x_scale="jac",
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
            max_nfev=iterations,
            args=(counted,),
        )
        new_rotations, new_translations, new_points = unpack(result.x)
        return new_rotations, new_translations, new_points, new_points @ new_rotations[:, 2].T + new_translations[:, 2]

    counted = used
    fitted_rotations, fitted_translations, active_points, depth = solve(counted)
    behind = counted & (depth <= 0)
    if behind.any() and 2 * behind.sum() < counted.sum():
        # A wrong observation can push its point behind a camera that saw it well, so leave out the whole point.
        counted = used & ~behind.any(axis=1, keepdims=True)
        if not counted.any():
            return rotations.copy(), translations.copy(), fitted_points
        fitted_rotations, fitted_translations, active_points, depth = solve(counted)
        behind = counted & (depth <= 0)
    if 2 * behind.sum() >= counted.sum():
        # A mirrored rig fits the same pixels with its depths reversed. Fall back to the complete starting geometry.
        fitted_rotations, fitted_translations, active_points = unpack(initial)
        depth = active_points @ fitted_rotations[:, 2].T + fitted_translations[:, 2]
        counted = used
    kept = (counted.sum(1) >= 2) & np.all(~counted | (depth > 0), axis=1)
    fitted_points[active] = np.where(kept[:, None], active_points, np.nan)
    return fitted_rotations, fitted_translations, fitted_points


def bundle_robust(
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    rotations: NDArray[np.float64],
    translations: NDArray[np.float64],
    points: NDArray[np.float64],
    nu: float,
    iterations: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Bundle adjustment under a Student-t reprojection model by iteratively reweighted least squares.

    Use :func:`~rfdetr._multiview.common.student_t_weight` on the squared Mahalanobis distances in each round.
    A point that is not a number has no distance, so its observations get no weight. Infinite degrees of freedom return
    the supplied fit unchanged.

    Args:
        normalized: Undistorted normalized observations, shape ``(M, V, 2)``.
        precision: Inverse covariances, shape ``(M, V, 2, 2)``.
        rotations: Start rotations, shape ``(V, 3, 3)``.
        translations: Start translations, shape ``(V, 3)``.
        points: Start points, shape ``(M, 3)``.
        nu: Degrees of freedom.
        iterations: Reweighting rounds.

    Returns:
        ``(rotations, translations, points)`` as :func:`bundle_adjust`.

    Examples:
        >>> rotations = np.broadcast_to(np.eye(3), (2, 3, 3))
        >>> translations = np.array([[0., 0., 0.], [1., 0., 0.]])
        >>> points = np.array([[0., 0., 5.]])
        >>> precision = np.broadcast_to(np.eye(2), (1, 2, 2, 2))
        >>> bundle_robust(np.array([[[0., 0.], [0.2, 0.]]]), precision,
        ...               rotations, translations, points, np.inf)[2] is points
        True
    """
    if not np.isfinite(nu):
        return rotations, translations, points
    used = np.any(precision, axis=(-1, -2))
    for _ in range(iterations):
        distance = mahalanobis(points, normalized, precision, _extrinsics(rotations, translations))
        fit = used & np.isfinite(distance)
        if not fit.any():
            break
        weight = np.zeros_like(distance)
        weight[fit] = student_t_weight(distance[fit], nu)
        rotations, translations, points = bundle_adjust(
            normalized, precision * weight[..., None, None], rotations, translations, points
        )
    return rotations, translations, points


def rig_errors(
    rotations: NDArray[np.float64],
    translations: NDArray[np.float64],
    points: NDArray[np.float64],
    cameras: list[Camera],
    truth: NDArray[np.float64],
) -> dict[str, Any]:
    """Score a reconstruction after the similarity that maps its camera centres onto the calibration.

    Args:
        rotations: Estimated rotations, shape ``(V, 3, 3)``.
        translations: Estimated translations, shape ``(V, 3)``.
        points: Estimated points, shape ``(M, 3)``.
        cameras: The calibration the reconstruction is scored against.
        truth: Ground-truth 3D joint of every point, shape ``(M, 3)``.

    Returns:
        Mean camera errors ``rotation`` (degrees) and ``centre`` (world units), the percent ``scale`` error against
        the true baseline of cameras 0 and 1, and aligned ``joints`` errors ``(M,)`` with NaN for missing points.

    Examples:
        >>> rotations = np.broadcast_to(np.eye(3), (3, 3, 3))
        >>> translations = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        >>> cameras = [Camera(np.eye(3), np.zeros(5), np.eye(3), translation) for translation in translations]
        >>> points = np.array([[0., 0., 5.]])
        >>> round(rig_errors(rotations, translations, points, cameras, points)["centre"], 9)
        0.0
    """
    centres = -np.einsum("vji,vj->vi", rotations, translations)
    reference = np.stack([camera.centre for camera in cameras])
    # Centre-only alignment cannot determine rotation about a line shared by all camera centres.
    if min(np.linalg.matrix_rank(centres - centres[0]), np.linalg.matrix_rank(reference - reference[0])) < 2:
        raise ValueError("Rig scoring requires non-collinear camera centres.")
    alignment_scale, alignment_rotation, alignment_translation = similarity_align(centres, reference)
    unit = np.linalg.norm(centres[1] - centres[0]) / np.linalg.norm(reference[1] - reference[0])
    return {
        "rotation": float(
            rotation_error(rotations @ alignment_rotation.T, np.stack([camera.rotation for camera in cameras])).mean()
        ),
        "centre": float(
            np.linalg.norm(
                alignment_scale * centres @ alignment_rotation.T + alignment_translation - reference, axis=1
            ).mean()
        ),
        "scale": float(100 * abs(alignment_scale * unit - 1)),
        "joints": np.linalg.norm(
            alignment_scale * points @ alignment_rotation.T + alignment_translation - truth, axis=1
        ),
    }


def window_rows(
    obs: Observations, window: int, min_points: int = pnp.MIN_POINTS, *, frame_ids: NDArray[np.int64] | None = None
) -> list[NDArray[np.int64]]:
    """Return the rows of each bundle-adjustment problem: ``window`` consecutive annotated frames each.

    Require :data:`MIN_PAIR_POINTS` rows seen by both baseline views and ``min_points`` of them in each other view.

    Args:
        obs: The correspondences.
        window: Annotated frames per problem.
        min_points: Fewest rows each other view shares with views 0 and 1.
        frame_ids: Sorted annotated timeline, including frames without correspondences. Defaults to observed frame IDs.

    Returns:
        One row-index array per qualifying window, in time order.

    Examples:
        >>> obs = Observations(np.zeros((8, 2, 2)), np.zeros((8, 2, 2, 2)), np.ones((8, 2)),
        ...                    np.ones((8, 2)), np.ones((8, 2), dtype=bool), np.arange(8),
        ...                    np.zeros((8, 3)), np.zeros(8, dtype=int))
        >>> [rows.size for rows in window_rows(obs, 1)]
        [8]
    """
    if window < 1:
        raise ValueError("Window size must be positive.")
    timeline = np.unique(obs.frame) if frame_ids is None else frame_ids
    position = np.searchsorted(timeline, obs.frame)
    if np.any(position >= len(timeline)) or not np.array_equal(timeline[position], obs.frame):
        raise ValueError("The annotated timeline must contain every observed frame.")
    seen = (obs.mask.sum(1) >= 2) & (position < len(timeline) // window * window)
    position = position // window
    base = obs.mask[:, 0] & obs.mask[:, 1]
    out = []
    for group in np.unique(position[seen]):
        rows = np.flatnonzero(seen & (position == group))
        shared = (base[rows, None] & obs.mask[rows, 2:]).sum(0)
        if base[rows].sum() >= MIN_PAIR_POINTS and (shared >= min_points).all():
            out.append(rows)
    return out


def _select_windows(obs: Observations, groups: list[NDArray[np.int64]]) -> tuple[Observations, list[NDArray[np.int64]]]:
    """Restrict observations and remap window indices before estimating any split-specific weights."""
    selected = np.unique(np.concatenate(groups)) if groups else np.empty(0, dtype=np.int64)
    subset = Observations(**{field.name: getattr(obs, field.name)[selected] for field in fields(obs)})
    return subset, [np.searchsorted(selected, rows) for rows in groups]


def fit_nu(
    obs: Observations,
    cameras: list[Camera],
    groups: list[NDArray[np.int64]],
    weighting: str,
    nus: tuple[float, ...] = pnp.NUS,
    seed: int = 0,
) -> float:
    """Pick the Student-t degrees of freedom of one weighting by held-out camera-centre error.

    Args:
        obs: The correspondences.
        cameras: The calibration the reconstructions are scored against.
        groups: Rows of the problems held out from the evaluation, from :func:`window_rows`.
        weighting: One of :data:`rfdetr._multiview.common.WEIGHTINGS`.
        nus: Candidate degrees of freedom.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        The candidate with the lowest mean log10 camera-centre error.

    Examples:
        >>> obs = Observations(np.empty((0, 0, 2)), np.empty((0, 0, 2, 2)), np.empty((0, 0)),
        ...                    np.empty((0, 0)), np.empty((0, 0), dtype=bool), np.empty(0, dtype=int),
        ...                    np.empty((0, 3)), np.empty(0, dtype=int))
        >>> fit_nu(obs, [], [], "unweighted")
        Traceback (most recent call last):
        ...
        ValueError: Student-t tuning needs at least one fitting window.
    """
    if not groups:
        raise ValueError("Student-t tuning needs at least one fitting window.")
    obs, groups = _select_windows(obs, groups)
    normalized = undistort_views(obs, cameras)
    precision = view_precisions(obs, normalized, cameras, weighting, seed)
    logs: dict[float, list[float]] = {nu: [] for nu in nus}
    for index, rows in enumerate(tqdm(groups, desc=f"fit nu, {weighting}", leave=False)):
        measured = normalized[rows]
        rotations, translations, points, used = incremental_init(measured, obs.xy[rows], obs.mask[rows], cameras, index)
        weighted_precision = precision[rows] * used[..., None, None]
        base = bundle_adjust(measured, weighted_precision, rotations, translations, points)
        for nu in nus:
            solution = bundle_robust(measured, weighted_precision, *base, nu)
            logs[nu].append(np.log10(max(rig_errors(*solution, cameras, obs.points[rows])["centre"], 1e-6)))
    return min(logs, key=lambda nu: float(np.mean(logs[nu])))


def rig_ladder(
    obs: Observations,
    cameras: list[Camera],
    groups: list[NDArray[np.int64]],
    nus: dict[str, float] | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Solve every problem with every row of the ladder and return the errors.

    Score the shared ``ransac`` start, bundle adjustment for each weighting, and robust fits for the entries in ``nus``.

    Args:
        obs: The correspondences.
        cameras: The calibration the reconstructions are scored against; the solver uses only the intrinsics.
        groups: Rows of each problem, from :func:`window_rows`.
        nus: Student-t degrees of freedom per weighting, fitted on held-out problems with :func:`fit_nu`.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        ``{metric: {row: (S,)}}`` for :data:`METRICS`, plus ``frame`` ``(S,)`` (first frame of each problem) and
        ``points`` ``(S,)`` (3D points of each problem).

    Examples:
        >>> obs = Observations(np.empty((0, 0, 2)), np.empty((0, 0, 2, 2)), np.empty((0, 0)),
        ...                    np.empty((0, 0)), np.empty((0, 0), dtype=bool), np.empty(0, dtype=int),
        ...                    np.empty((0, 3)), np.empty(0, dtype=int))
        >>> rig_ladder(obs, [], [])["rotation"]["ransac"].size
        0
    """
    obs, groups = _select_windows(obs, groups)
    normalized = undistort_views(obs, cameras)
    precisions = (
        {weighting: view_precisions(obs, normalized, cameras, weighting, seed) for weighting in WEIGHTINGS}
        if groups
        else {}
    )
    names = ["ransac", *WEIGHTINGS, *(f"{weighting}+robust" for weighting in WEIGHTINGS if nus and weighting in nus)]
    results: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    for index, rows in enumerate(tqdm(groups, desc="rig ladder", leave=False)):
        measured = normalized[rows]
        rotations, translations, points, used = incremental_init(measured, obs.xy[rows], obs.mask[rows], cameras, index)
        solutions = {"ransac": (rotations, translations, points)}
        for weighting, precision in precisions.items():
            weighted_precision = precision[rows] * used[..., None, None]
            solutions[weighting] = bundle_adjust(measured, weighted_precision, rotations, translations, points)
            if nus and weighting in nus:
                solutions[f"{weighting}+robust"] = bundle_robust(
                    measured, weighted_precision, *solutions[weighting], nus[weighting]
                )
        for name, solution in solutions.items():
            results[name].append(rig_errors(*solution, cameras, obs.points[rows]))
    keep = [
        np.all([np.isfinite(records[index]["joints"]) for records in results.values()], axis=0)
        for index in range(len(groups))
    ]
    out: dict[str, Any] = {
        metric: {name: np.array([record[metric] for record in records]) for name, records in results.items()}
        for metric in METRICS[:3]
    }
    out["mpjpe"] = {
        name: np.array([record["joints"][mask].mean() if mask.any() else np.nan for record, mask in zip(records, keep)])
        for name, records in results.items()
    }
    out["frame"] = np.array([obs.frame[rows[0]] for rows in groups], dtype=np.int64)
    out["points"] = np.array([len(rows) for rows in groups], dtype=np.int64)
    return out
