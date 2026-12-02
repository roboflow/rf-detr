# ------------------------------------------------------------------------
# RF-DETR
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Camera rig self-calibration from people: the extrinsics of several cameras from 2D keypoints alone.

The intrinsics are known; the extrinsics and the 3D joints are not. A correspondence is the same person and joint
predicted in two or more views. Every row of the ladder starts from the same incremental reconstruction (OpenCV's five-
point essential matrix of views 0 and 1, triangulation, OpenCV's RANSAC perspective-n-point for the other views) and is
refined by bundle adjustment that differs only in the pixel covariance each keypoint gets
(:data:`rfdetr._multiview.common.WEIGHTINGS`), moved to undistorted normalized coordinates through the distortion
Jacobian. The adjustment is Levenberg-Marquardt on the Mahalanobis reprojection error with the 3D points eliminated
(Schur complement); camera 0 is fixed and the unit length of the translation of camera 1 fixes the scale. Scores are
taken after the similarity that maps the estimated camera centres onto the calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from numpy.typing import NDArray

from rfdetr._multiview import pnp
from rfdetr._multiview.common import CHI2_MEDIAN, WEIGHTINGS, Camera, normalized_precision, pixel_covariance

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
        return len(self.frame)


def rotation_error(rotations: NDArray[np.float64], reference_rotations: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the angle in degrees of ``rotations @ reference_rotations.T``, exact near zero.

    Args:
        rotations: Rotations, shape ``(..., 3, 3)``.
        reference_rotations: Reference rotations of the same shape.

    Returns:
        Angles, shape ``(...)``.

    Examples:
        >>> import numpy as np
        >>> quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        >>> round(float(rotation_error(quarter_turn, np.eye(3))), 6)
        90.0
    """
    chord = np.linalg.norm(rotations - reference_rotations, axis=(-2, -1))
    return np.asarray(np.degrees(2 * np.arcsin(np.clip(chord / np.sqrt(8), 0, 1))), dtype=np.float64)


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
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> source = rng.normal(size=(6, 3))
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


def _sqrt_psd(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Symmetric square root of positive semi-definite matrices ``(..., n, n)``."""
    values, vectors = np.linalg.eigh(matrix)
    return np.asarray(
        (vectors * np.sqrt(np.clip(values, 0, None))[..., None, :]) @ np.swapaxes(vectors, -1, -2), dtype=np.float64
    )


def _point_terms(
    points: NDArray[np.float64], normalized: NDArray[np.float64], extrinsics: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Reprojection residual ``(N, V, 2)``, its Jacobian in the point ``(N, V, 2, 3)`` and depth ``(N, V)``."""
    cam = np.einsum("vij,nj->nvi", extrinsics[:, :, :3], points) + extrinsics[:, :, 3]
    depth = cam[..., 2]
    safe = np.where(np.abs(depth) > 1e-9, depth, 1e-9)
    projected = cam[..., :2] / safe[..., None]
    projected_jacobian = np.zeros(projected.shape + (3,))
    projected_jacobian[..., 0, 0] = projected_jacobian[..., 1, 1] = 1 / safe
    projected_jacobian[..., :, 2] = -projected / safe[..., None]
    return projected - normalized, projected_jacobian @ extrinsics[None, :, :, :3], depth


def _point_cost(
    residual: NDArray[np.float64], depth: NDArray[np.float64], precision: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Weighted reprojection cost per point ``(N,)``; infinite when a used view sees the point behind it."""
    distance = np.einsum("nvi,nvij,nvj->nv", residual, precision, residual)
    used = np.abs(precision).sum((-1, -2)) > 0
    return np.asarray(np.where((used & (depth <= 0)).any(1), np.inf, distance.sum(1)), dtype=np.float64)


def triangulate(
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    extrinsics: NDArray[np.float64],
    iterations: int = 10,
) -> NDArray[np.float64]:
    """Triangulate points from several views by a whitened DLT followed by Gauss-Newton on the weighted reprojection.

    Args:
        normalized: Undistorted normalized observations, shape ``(N, V, 2)``.
        precision: Inverse covariances in the same coordinates, shape ``(N, V, 2, 2)``; zero marks an unused view.
        extrinsics: Camera ``[rotation | translation]`` matrices, shape ``(V, 3, 4)``.
        iterations: Gauss-Newton steps.

    Returns:
        Points, shape ``(N, 3)``; NaN for points seen by fewer than two views.

    Examples:
        >>> import numpy as np
        >>> extrinsics = np.array([np.hstack([np.eye(3), [[0.0], [0.0], [5.0]]]),
        ...                        np.hstack([np.eye(3), [[-2.0], [0.0], [5.0]]])])
        >>> point = np.array([[0.5, 0.2, 1.0]])
        >>> cam = np.einsum("vij,nj->nvi", extrinsics[:, :, :3], point) + extrinsics[:, :, 3]
        >>> normalized = cam[..., :2] / cam[..., 2:]
        >>> precision = np.broadcast_to(np.eye(2), (1, 2, 2, 2)).copy()
        >>> bool(np.allclose(triangulate(normalized, precision, extrinsics), point))
        True
    """
    # world units divided by the camera distance keep the homogeneous columns comparable (Hartley)
    scale = np.linalg.norm(extrinsics[:, :, 3], axis=1).mean()
    conditioned = np.concatenate([extrinsics[:, :, :3] * scale, extrinsics[:, :, 3:]], axis=2)
    rows = normalized[..., :, None] * conditioned[None, :, 2:3, :] - conditioned[None, :, :2, :]
    rows = (_sqrt_psd(precision) @ rows).reshape(len(normalized), -1, 4)
    homogeneous = np.linalg.svd(rows)[2][:, -1]
    points = scale * homogeneous[:, :3] / np.where(np.abs(homogeneous[:, 3:]) > 1e-12, homogeneous[:, 3:], 1e-12)
    residual, jac, depth = _point_terms(points, normalized, extrinsics)
    cost = _point_cost(residual, depth, precision)
    active = np.arange(len(points))  # a rejected step would repeat itself, so only rows that just improved go on
    for _ in range(iterations):
        if not len(active):
            break
        weights = precision[active]
        weighted = np.swapaxes(jac, -1, -2) @ weights
        hessian = (weighted @ jac).sum(1)
        gradient = (weighted @ residual[..., None]).sum(1)
        trace = np.trace(hessian, axis1=1, axis2=2)
        hessian += np.where(trace > 0, 1e-9 * trace, 1.0)[:, None, None] * np.eye(3)
        step = points[active] - np.linalg.solve(hessian, gradient)[..., 0]
        step_residual, step_jac, step_depth = _point_terms(step, normalized[active], extrinsics)
        step_cost = _point_cost(step_residual, step_depth, weights)
        better = step_cost < cost[active]
        active = active[better]
        points[active], cost[active] = step[better], step_cost[better]
        residual, jac = step_residual[better], step_jac[better]
    points[(np.abs(precision).sum((-1, -2)) > 0).sum(1) < 2] = np.nan
    return np.asarray(points, dtype=np.float64)


def mahalanobis(
    points: NDArray[np.float64],
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    extrinsics: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the squared Mahalanobis reprojection distance of every point in every view, shape ``(N, V)``."""
    residual = _point_terms(points, normalized, extrinsics)[0]
    return np.asarray(np.einsum("nvi,nvij,nvj->nv", residual, precision, residual), dtype=np.float64)


def undistort_views(obs: Observations, cameras: list[Camera]) -> NDArray[np.float64]:
    """Return the undistorted normalized observations of every view, shape ``(N, V, 2)``; zero where unseen."""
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
    """Return the pose of camera 2 relative to camera 1 from OpenCV's five-point RANSAC essential matrix.

    ``cv2`` is imported here because it is an optional dependency. Without consensus it falls back to least median of
    squares on every correspondence.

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
    return np.concatenate([rotations, translations[..., None]], -1)


def incremental_init(
    normalized: NDArray[np.float64],
    pixels: NDArray[np.float64],
    mask: NDArray[np.bool_],
    cameras: list[Camera],
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Return the common start of the bundle adjustments of one problem, all of it unweighted.

    The essential matrix of views 0 and 1, its RANSAC inliers triangulated, OpenCV's RANSAC perspective-n-point for
    each other view on the inliers it sees (on every correspondence of views 0 and 1 it sees when fewer than
    :data:`rfdetr._multiview.pnp.MIN_POINTS` are inliers), then every point triangulated from all views. Camera 0 sits
    at the origin and ``|t_1| = 1``.

    Args:
        normalized: Undistorted normalized observations, shape ``(M, V, 2)``.
        pixels: Distorted pixel observations, shape ``(M, V, 2)``.
        mask: Which views saw each row, shape ``(M, V)``.
        cameras: Cameras whose intrinsics are used.
        seed: Seed of OpenCV's random generator.

    Returns:
        ``(rotations, translations, points, used)`` of shapes ``(V, 3, 3)``, ``(V, 3)``, ``(M, 3)`` and ``(M, V)``;
        ``used`` drops the observations whose start point lies behind the camera.
    """
    views = mask.shape[1]
    unit = np.zeros(mask.shape + (2, 2))
    for view in range(views):
        unit[mask[:, view], view] = normalized_precision(
            np.broadcast_to(np.eye(2), (int(mask[:, view].sum()), 2, 2)), normalized[mask[:, view], view], cameras[view]
        )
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
        view_rotations, view_translations = pnp.ransac([first[seen]], [pixels[seen, view]], cameras[view])
        rotations[view], translations[view] = view_rotations[0], view_translations[0]
    points = triangulate(normalized, unit, _extrinsics(rotations, translations))
    depth = np.einsum("vj,mj->mv", rotations[:, 2], points) + translations[:, 2]
    return rotations, translations, points, mask & (depth > 0)


def _tangent(translation: NDArray[np.float64]) -> NDArray[np.float64]:
    """Orthonormal bases ``(..., 3, 2)`` of the planes perpendicular to unit vectors ``translation``."""
    axis = np.where(np.abs(translation[..., :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    first = np.cross(translation, axis)
    first /= np.linalg.norm(first, axis=-1, keepdims=True)
    return np.stack([first, np.cross(translation, first)], -1)


def _gauge(first_translation: NDArray[np.float64], views: int) -> NDArray[np.float64]:
    """Map ``(V, 6, C)`` from the free parameters to each camera's (rotation, translation) step.

    Camera 0 is fixed and camera 1 moves its translation in the tangent plane of the unit sphere at
    ``first_translation``.
    """
    out = np.zeros((views, 6, 5 + 6 * (views - 2)))
    out[1, :3, :3] = np.eye(3)
    out[1, 3:, 3:5] = _tangent(first_translation)
    for view in range(2, views):
        out[view, :, 6 * view - 7 : 6 * view - 1] = np.eye(6)
    return out


def _bundle_terms(
    rotations: NDArray[np.float64],
    translations: NDArray[np.float64],
    points: NDArray[np.float64],
    normalized: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the residual, the Jacobians in the points and in the cameras, and the depth, each ``(M, V, ...)``."""
    residual, jac, depth = pnp._residuals(
        rotations,
        translations,
        np.broadcast_to(points, (len(rotations),) + points.shape),
        np.swapaxes(normalized, 0, 1),
    )
    point_jac = (
        jac[..., 3:] @ rotations[:, None]
    )  # d cam / d translation is the identity, so those columns are d projected / d cam
    return np.swapaxes(residual, 0, 1), np.swapaxes(point_jac, 0, 1), np.swapaxes(jac, 0, 1), depth.T


def _bundle_cost(residual: NDArray[np.float64], depth: NDArray[np.float64], precision: NDArray[np.float64]) -> float:
    """Mahalanobis reprojection cost of one problem; infinite when a used observation lies behind its camera."""
    used = np.abs(precision).sum((-1, -2)) > 0
    if (used & (depth <= 0)).any():
        return float(np.inf)
    return float(np.einsum("mvi,mvij,mvj->", residual, precision, residual))


def _schur_step(
    point_jac: NDArray[np.float64],
    camera_jac: NDArray[np.float64],
    precision: NDArray[np.float64],
    residual: NDArray[np.float64],
    damping: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Levenberg-Marquardt step ``(camera [C], points [M, 3])``: reduced camera system, then back-substitution."""
    weighted_p, weighted_c = precision @ point_jac, precision @ camera_jac
    hpp = np.einsum("mvki,mvkj->mij", point_jac, weighted_p)
    hcp = np.einsum("mvki,mvkj->mij", camera_jac, weighted_p)
    hcc = np.einsum("mvki,mvkj->ij", camera_jac, weighted_c)
    point_gradient = np.einsum("mvki,mvk->mi", weighted_p, residual)
    camera_gradient = np.einsum("mvki,mvk->i", weighted_c, residual)
    trace = np.trace(hpp, axis1=1, axis2=2)
    floor = np.where(trace > 0, 1e-9 * trace, 1.0)  # points no used view sees: zero step
    hpp = hpp + (damping * np.einsum("mii->mi", hpp) + floor[:, None])[..., None] * np.eye(3)
    hcc = hcc + np.diag(damping * np.diag(hcc) + 1e-12 * np.trace(hcc) / len(hcc))
    inverse = np.linalg.inv(hpp)
    coupling = hcp @ inverse
    reduced = hcc - np.einsum("mik,mjk->ij", coupling, hcp)
    camera = np.linalg.solve(reduced, -camera_gradient + np.einsum("mik,mk->i", coupling, point_gradient))
    points = -np.einsum("mij,mj->mi", inverse, point_gradient + np.einsum("mki,k->mi", hcp, camera))
    return camera, points


def bundle_adjust(
    normalized: NDArray[np.float64],
    precision: NDArray[np.float64],
    rotations: NDArray[np.float64],
    translations: NDArray[np.float64],
    points: NDArray[np.float64],
    iterations: int = 50,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Refine cameras and points by Levenberg-Marquardt on the Mahalanobis reprojection error.

    The point blocks are eliminated (Schur complement). Camera 0 stays fixed and camera 1's translation keeps unit
    length, the gauge.

    Args:
        normalized: Undistorted normalized observations, shape ``(M, V, 2)``.
        precision: Inverse covariances in the same coordinates, shape ``(M, V, 2, 2)``; zero marks an unused view.
        rotations: Start rotations, shape ``(V, 3, 3)``.
        translations: Start translations, shape ``(V, 3)``.
        points: Start points, shape ``(M, 3)``.
        iterations: Levenberg-Marquardt iterations.

    Returns:
        ``(rotations, translations, points)``; points seen by fewer than two used views come back NaN.
    """
    used = np.abs(precision).sum((-1, -2)) > 0
    active = used.sum(1) >= 2
    if not active.any():
        return rotations.copy(), translations.copy(), np.full_like(points, np.nan)
    precision = precision * active[:, None, None, None]
    rotations, translations, points = (
        rotations.copy(),
        translations.copy(),
        np.where(active[:, None] & np.isfinite(points), points, 0.0),
    )
    residual, point_jac, camera_jac, depth = _bundle_terms(rotations, translations, points, normalized)
    cost, damping = _bundle_cost(residual, depth, precision), 1e-3
    for _ in range(iterations):
        maps = _gauge(translations[1], len(rotations))
        step = _schur_step(point_jac, np.einsum("mvik,vkc->mvic", camera_jac, maps), precision, residual, damping)
        local = np.einsum("vkc,c->vk", maps, step[0])
        new_translations = translations + local[:, 3:]
        new_translations[1] /= np.linalg.norm(new_translations[1])
        candidate = (pnp.rotation(local[:, :3]) @ rotations, new_translations, points + step[1])
        terms = _bundle_terms(*candidate, normalized)
        new_cost = _bundle_cost(terms[0], terms[3], precision)
        if new_cost < cost:
            converged = cost - new_cost <= 1e-12 * cost
            (rotations, translations, points), (residual, point_jac, camera_jac, depth) = candidate, terms
            cost, damping = new_cost, max(damping / 10, 1e-12)
            if converged:
                break
        else:
            damping *= 10
            if damping > 1e8:
                break
    points[~active] = np.nan
    return rotations, translations, points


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

    Each observation's precision is multiplied by ``(nu + 2) / (nu + d^2 / scale)``, with ``d^2`` its squared
    Mahalanobis distance and ``scale`` the problem's median ``d^2`` over :data:`rfdetr._multiview.common.CHI2_MEDIAN`.
    ``nu = inf`` is the plain fit.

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
    """
    if not np.isfinite(nu):
        return rotations, translations, points
    used = np.abs(precision).sum((-1, -2)) > 0
    for _ in range(iterations):
        distance = mahalanobis(points, normalized, precision, _extrinsics(rotations, translations))
        observed = distance[used & np.isfinite(distance)]
        if not observed.size:
            break
        scale = np.median(observed) / CHI2_MEDIAN
        weight = (nu + 2) / (nu + distance / max(scale, 1e-12))
        weight = np.where(np.isfinite(weight), weight, 1.0)  # points left out of the fit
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
        ``rotation`` (degrees) and ``centre`` (world units), each the mean over cameras; ``scale`` (percent), the
        error of the alignment's scale against the true baseline of cameras 0 and 1 (the length the gauge makes the
        unit, which the alignment absorbs); and ``joints`` ``(M,)``, the aligned point errors (NaN where the point is).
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

    A window qualifies when the incremental start can run: at least :data:`MIN_PAIR_POINTS` rows seen by views 0 and
    1, and at least ``min_points`` of them also seen by each other view. Only the masks decide, so every weighting
    solves the same problems.

    Args:
        obs: The correspondences.
        window: Annotated frames per problem.
        min_points: Fewest rows each other view shares with views 0 and 1.
        frame_ids: Sorted annotated timeline, including frames without correspondences. Defaults to observed frame IDs.

    Returns:
        One row-index array per qualifying window, in time order.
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


def _start(
    obs: Observations, normalized: NDArray[np.float64], cameras: list[Camera], rows: NDArray[np.int64], seed: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    return incremental_init(normalized[rows], obs.xy[rows], obs.mask[rows], cameras, seed)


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
    """
    if not groups:
        raise ValueError("Student-t tuning needs at least one fitting window.")
    obs, groups = _select_windows(obs, groups)
    normalized = undistort_views(obs, cameras)
    precision = view_precisions(obs, normalized, cameras, weighting, seed)
    logs: dict[float, list[float]] = {nu: [] for nu in nus}
    for index, rows in enumerate(groups):
        rotations, translations, points, used = _start(obs, normalized, cameras, rows, index)
        weighted_precision = precision[rows] * used[..., None, None]
        base = bundle_adjust(normalized[rows], weighted_precision, rotations, translations, points)
        for nu in nus:
            solution = bundle_robust(normalized[rows], weighted_precision, *base, nu)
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

    Rows: ``ransac`` (the incremental start every other row begins from, no bundle adjustment), each of
    :data:`rfdetr._multiview.common.WEIGHTINGS` (bundle adjustment under that weighting; ``unweighted`` is the standard
    pipeline), and ``<weighting>+robust`` for every weighting in ``nus``.

    Args:
        obs: The correspondences.
        cameras: The calibration the reconstructions are scored against; the solver uses only the intrinsics.
        groups: Rows of each problem, from :func:`window_rows`.
        nus: Student-t degrees of freedom per weighting, fitted on held-out problems with :func:`fit_nu`.
        seed: Seed of the ``permuted`` shuffle.

    Returns:
        ``{metric: {row: (S,)}}`` for :data:`METRICS`, plus ``frame`` ``(S,)`` (first frame of each problem) and
        ``points`` ``(S,)`` (3D points of each problem).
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
    for index, rows in enumerate(groups):
        rotations, translations, points, used = _start(obs, normalized, cameras, rows, index)
        solutions = {"ransac": (rotations, translations, points)}
        for weighting, precision in precisions.items():
            weighted_precision = precision[rows] * used[..., None, None]
            solutions[weighting] = bundle_adjust(normalized[rows], weighted_precision, rotations, translations, points)
            if nus and weighting in nus:
                solutions[f"{weighting}+robust"] = bundle_robust(
                    normalized[rows], weighted_precision, *solutions[weighting], nus[weighting]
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
